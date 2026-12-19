require "test_helper"

# The household sign-in tests run OmniAuth in test_mode, which skips the
# real strategy. This one runs the real request phase (omniauth +
# omniauth-google-oauth2 + oauth2 build the Google URL), so gem bumps on that
# chain are caught. The callback's token exchange with Google is not covered.
class OmniauthRequestPhaseTest < ActionDispatch::IntegrationTest
  setup do
    @forgery = ActionController::Base.allow_forgery_protection
    ActionController::Base.allow_forgery_protection = true # as in production
    OmniAuth.config.test_mode = false
  end

  teardown do
    ActionController::Base.allow_forgery_protection = @forgery
  end

  test "posting the sign-in form with a CSRF token redirects to Google with a state" do
    get household_login_path
    token = css_select("form[action='/auth/google_oauth2'] input[name='authenticity_token']").first["value"]

    post "/auth/google_oauth2", params: { authenticity_token: token }

    assert_response :redirect
    location = URI.parse(response.location)
    assert_equal "accounts.google.com", location.host
    query = Rack::Utils.parse_query(location.query)
    assert_equal "code", query["response_type"]
    assert_equal "select_account", query["prompt"]
    assert_equal "http://www.example.com/auth/google_oauth2/callback", query["redirect_uri"]
    assert query["state"].present?, "the request phase must set a CSRF state"
  end

  test "sign-in starts on every address the site is served from" do
    %w[smarttinmen.com www.smarttinmen.com smart-tinmen-website-a91f0eccd293.herokuapp.com localhost 127.0.0.1].each do |name|
      host! name
      start_sign_in
      location = URI.parse(response.location)
      assert_equal "accounts.google.com", location.host, name
      assert_equal "http://#{name}/auth/google_oauth2/callback", Rack::Utils.parse_query(location.query)["redirect_uri"]
    end
  end

  test "sign-in does not start, or finish, on another address" do
    host! "smarttinmen.com.example.org"
    start_sign_in
    assert_match %r{/auth/failure\?message=invalid_host}, response.location

    host! "smarttinmen.com"
    start_sign_in("X-Forwarded-Host" => "example.org")
    assert_match %r{/auth/failure\?message=invalid_host}, response.location

    get "/auth/google_oauth2/callback", headers: { "X-Forwarded-Host" => "example.org" }
    assert_match %r{/auth/failure\?message=invalid_host}, response.location
  end

  test "posting the sign-in form without a CSRF token does not reach Google" do
    get household_login_path
    post "/auth/google_oauth2"

    assert_response :redirect
    assert_match %r{/auth/failure\?message=}, response.location
  end

  test "a GET to the sign-in endpoint does not start the flow" do
    get "/auth/google_oauth2"
    assert_not_equal "accounts.google.com", (URI.parse(response.location).host if response.redirect?)
  end

  private

  def start_sign_in(headers = {})
    get household_login_path
    token = css_select("form[action='/auth/google_oauth2'] input[name='authenticity_token']").first["value"]
    post "/auth/google_oauth2", params: { authenticity_token: token }, headers: headers
    assert_response :redirect
  end
end
