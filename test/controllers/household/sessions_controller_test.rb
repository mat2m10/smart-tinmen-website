require "test_helper"

# The public pages skip the session (no cookie); the household app must keep
# its session cookie and gets a slightly wider Content Security Policy.
class Household::SessionsControllerTest < ActionDispatch::IntegrationTest
  setup do
    @forgery = ActionController::Base.allow_forgery_protection
    ActionController::Base.allow_forgery_protection = true # as in production: the CSRF token lives in the session
    OmniAuth.config.test_mode = true
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice@example.com", info: { email: "alice@example.com", first_name: "Test" })
  end

  teardown do
    ActionController::Base.allow_forgery_protection = @forgery
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  test "the login page keeps its session cookie and CSRF token" do
    get household_login_path
    assert_response :success
    assert_match(/_smart_tinmen_website_session=/, response.headers["Set-Cookie"].to_s)
    assert_select "meta[name='csrf-token']"
    nonce = response.headers["Content-Security-Policy"][/script-src 'self' 'nonce-([^']+)'/, 1]
    assert nonce.present?, "first visit without a session must still get a nonce"
    assert_select "script[type='importmap'][nonce=?]", nonce
  end

  test "signing in sets the session cookie and the board stays reachable" do
    get "/auth/google_oauth2/callback"
    assert_redirected_to household_root_path
    assert_match(/_smart_tinmen_website_session=/, response.headers["Set-Cookie"].to_s)

    follow_redirect!
    assert_response :success
    assert_select ".hh-appbar"

    # With a session the nonce is stable, so Turbo visits keep the same importmap.
    nonce = response.headers["Content-Security-Policy"][/'nonce-([^']+)'/, 1]
    get household_agenda_path
    assert_equal nonce, response.headers["Content-Security-Policy"][/'nonce-([^']+)'/, 1]
  end

  test "the Google sign-in form may post on to Google" do
    get household_login_path
    assert_includes response.headers["Content-Security-Policy"], "form-action 'self' https://accounts.google.com"
  end

  test "the household keeps Google Fonts in its policy" do
    get household_login_path
    csp = response.headers["Content-Security-Policy"]
    assert_match(%r{style-src 'self' https://fonts.googleapis.com 'nonce-}, csp)
    assert_includes csp, "font-src 'self' https://fonts.gstatic.com"
  end

  test "household pages allow member colours and blob previews, scripts stay nonce-only" do
    get "/auth/google_oauth2/callback"
    get household_root_path
    csp = response.headers["Content-Security-Policy"]
    assert_match(%r{style-src 'self' https://fonts.googleapis.com 'nonce-}, csp)
    assert_includes csp, "font-src 'self' https://fonts.gstatic.com"
    assert_includes csp, "style-src-attr 'unsafe-inline'"
    assert_includes csp, "img-src 'self' data: blob:"
    assert_includes csp, "media-src 'self' blob:"
    assert_includes csp, "form-action 'self';"
    assert_match(/script-src 'self' 'nonce-[^']+'/, csp)
    assert_no_match(/script-src[^;]*unsafe/, csp)
  end
end
