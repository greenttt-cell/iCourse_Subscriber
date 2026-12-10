import base64
import json
import unittest
from urllib.parse import urlencode
from unittest.mock import Mock, patch

import requests

import main
from src.api.webvpn import SecondFactorError, WebVPNSession, get_vpn_url, totp_code
from src.runtime import config


TEST_TOTP_SECRET = base64.b32encode(b'12345678901234567890').decode('ascii')


def response(status=200, *, location=None, text='', url='', data=None):
    value = requests.Response()
    value.raw = Mock()
    value.status_code = status
    value.url = url
    value._content = text.encode('utf-8')
    if location:
        value.headers['Location'] = location
    if data is not None:
        value._content = json.dumps(data).encode('utf-8')
    return value


class WebVPNLoginTests(unittest.TestCase):
    def setUp(self):
        self.vpn = WebVPNSession()
        self.vpn.session = Mock()

    def test_portal_initialization_preserves_session_and_follows_redirects(self):
        query = urlencode({'lck': 'local-test-context', 'entityId': config.WEBVPN_BASE})
        self.vpn.session.get.side_effect = [
            response(302, location=f'{config.IDP_BASE}/authserver/login'),
            response(301, location='/idp/authCenter/authenticate'),
            response(302, location=f'/ac/#/login?{query}'),
        ]
        self.assertEqual(self.vpn._get_auth_context(), ('local-test-context', config.WEBVPN_BASE))
        calls = self.vpn.session.get.call_args_list
        self.assertEqual(calls[0].args[0], config.WEBVPN_BASE + '/login?cas_login=true')
        self.assertEqual(calls[2].args[0], config.IDP_BASE + '/idp/authCenter/authenticate')
        self.assertTrue(all(c.kwargs['allow_redirects'] is False for c in calls))

    def test_portal_rejects_redirects_outside_school(self):
        self.vpn.session.get.return_value = response(302, location='https://example.invalid/login')
        with self.assertRaisesRegex(RuntimeError, 'Unexpected WebVPN authentication redirect'):
            self.vpn._get_auth_context()
        self.vpn.session.get.assert_called_once()

    def test_single_use_ticket_is_not_replayed_on_timeout(self):
        self.vpn.session.get.side_effect = requests.Timeout()
        jar = requests.cookies.RequestsCookieJar()
        self.vpn.session.cookies = jar
        ticket = config.WEBVPN_BASE + '/login?ticket=local-fixture'
        with self.assertRaisesRegex(RuntimeError, "ticket exchange timed out"):
            self.vpn._establish_session(ticket)
        self.vpn.session.get.assert_called_once_with(ticket, allow_redirects=True, timeout=90)
        self.vpn.session.get.reset_mock()
        jar.set('wengine_vpn_ticket', 'mock-cookie', domain='webvpn.fudan.edu.cn', path='/')
        self.vpn._establish_session(ticket)
        self.vpn.session.get.assert_called_once_with(ticket, allow_redirects=True, timeout=90)

    def test_ticket_exchange_error_reports_status_without_ticket(self):
        ticket = config.WEBVPN_BASE + '/login?ticket=local-fixture'
        self.vpn.session.get.return_value = response(403, url=ticket)
        with self.assertRaisesRegex(RuntimeError, r'^WebVPN ticket exchange failed \(HTTP 403\)$'):
            self.vpn._establish_session(ticket)

    def test_successful_existing_service_needs_no_portal_homepage(self):
        self.vpn.session.get.return_value = response(data={'code': 0})
        self.assertTrue(self.vpn.authenticate_icourse('test-user', 'fixture-password'))
        self.vpn.session.get.assert_called_once_with(
            get_vpn_url(config.ICOURSE_BASE + '/userapi/v1/infosimple'), timeout=10)
        self.vpn.session.post.assert_not_called()

    def configure_cas(self, final_code, *, second_factor=False):
        self.vpn.session.get.side_effect = [
            response(data={'code': 401}),
            response(url=config.IDP_BASE + '/ac/?lck=local-fixture'),
            response(data={'data': 'rsa-fixture'}),
            response(),
            response(data={'code': final_code}),
        ]
        replies = [response(data={'data': [{'moduleCode': 'userAndPwd', 'authChainCode': 'fixture-chain'}]})]
        if second_factor:
            replies.extend([
                response(data={'code': 200, 'second': True, 'moduleCodes': ['userAndOtp'],
                               'requestNumber': 'fixture-request', 'authChainCode': 'fixture-otp-chain'}),
                response(data={'code': 200, 'loginToken': 'local-token'}),
            ])
        else:
            replies.append(response(data={'code': 200, 'loginToken': 'local-token'}))
        replies.append(response(text=f'locationValue="{config.ICOURSE_BASE}/?ticket=local-fixture"'))
        self.vpn.session.post.side_effect = replies
        self.enterContext(patch.object(self.vpn, '_encrypt_password', return_value='fixture-encrypted-password'))

    def test_cas_checks_actual_service_and_rejects_false_success(self):
        self.configure_cas(final_code=401)
        with self.assertRaisesRegex(RuntimeError, 'iCourse session could not be verified'):
            self.vpn.authenticate_icourse('test-user', 'fixture-password')
        self.assertNotIn(config.WEBVPN_BASE + '/', [c.args[0] for c in self.vpn.session.get.call_args_list])

    def test_cas_services_second_factor_and_validates_session(self):
        self.configure_cas(final_code=0, second_factor=True)
        with patch.object(config, 'TOTP_SECRET', TEST_TOTP_SECRET), patch('src.api.webvpn.time.time', return_value=59):
            self.assertTrue(self.vpn.authenticate_icourse('test-user', 'fixture-password'))
        otp_request = self.vpn.session.post.call_args_list[2]
        self.assertEqual(otp_request.args[0], get_vpn_url(config.IDP_BASE + '/idp/authn/authExecute'))
        self.assertEqual(otp_request.kwargs['json']['authPara']['otpCode'], '287082')

    def test_direct_login_continues_with_second_factor_only_when_offered(self):
        self.vpn.session.post.side_effect = [
            response(data={'code': 200, 'second': True, 'moduleCodes': ['userAndOtp'],
                           'requestNumber': 'fixture-request', 'authChainCode': 'fixture-chain'}),
            response(data={'code': 200, 'loginToken': 'local-token'}),
        ]
        with patch.object(config, 'TOTP_SECRET', TEST_TOTP_SECRET):
            token = self.vpn._auth_execute('test-user', 'fixture-password', 'context', 'entity', 'chain', 'chain_type')
        self.assertEqual(token, 'local-token')
        self.assertEqual(self.vpn.session.post.call_count, 2)

    def test_missing_dynamic_code_key_stops_without_resubmitting_password(self):
        self.configure_cas(final_code=0, second_factor=True)
        with patch.object(config, 'TOTP_SECRET', ''), patch('main.WebVPNSession', return_value=self.vpn) as constructor, \
                patch.object(self.vpn, 'login'):
            with self.assertRaisesRegex(SecondFactorError, 'UIS_TOTP_SECRET'):
                main.login_with_retry()
        constructor.assert_called_once()
        self.vpn.session.close.assert_called_once()
        self.assertEqual(self.vpn.session.post.call_count, 2)

    def test_totp_standard_vector_and_invalid_base32(self):
        self.assertEqual(totp_code(TEST_TOTP_SECRET, 59), '287082')
        with self.assertRaisesRegex(SecondFactorError, 'Base32'):
            totp_code('invalid!')
