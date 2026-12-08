require "application_system_test_case"

# Loads the public site and the household app in Chrome with the real policy
# and fails on any Content Security Policy violation in the console.
class ContentSecurityPolicyTest < ApplicationSystemTestCase
  driven_by :selenium, using: :headless_chrome, screen_size: [ 1400, 1400 ] do |options|
    options.add_option("goog:loggingPrefs", { browser: "ALL" })
  end

  setup do
    @old = ENV["HOUSEHOLD_EMAILS"]
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com"
    OmniAuth.config.test_mode = true
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice@example.com", info: { email: "alice@example.com", first_name: "Test" })
  end

  teardown do
    ENV["HOUSEHOLD_EMAILS"] = @old
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  test "the home page runs its scripts without CSP violations" do
    visit root_url
    assert_selector "#field-lab [data-field-lab-ready]"
    assert_no_csp_violations
  end

  test "the household app renders and runs its scripts without CSP violations" do
    visit household_login_url
    assert_button "Sign in with Google"
    assert_no_csp_violations

    visit "/auth/google_oauth2/callback"
    assert_selector ".hh-appbar"
    assert_selector "body[data-controller='badge']"
    [ household_agenda_url, household_notes_url, household_lists_url, household_completions_url, household_profile_url, household_root_url ].each do |url|
      visit url
      assert_selector ".hh-page"
      assert_no_csp_violations
    end
    click_on "Agenda" # a Turbo visit keeps the same nonce and the importmap
    assert_selector "nav a[aria-current='page']", text: "Agenda"
    assert_no_csp_violations
  end

  private

  def assert_no_csp_violations
    messages = page.driver.browser.logs.get(:browser).map(&:message)
    violations = messages.grep(/Content.Security.Policy|Refused to/i)
    assert_empty violations, "CSP violations on #{page.current_url}: #{violations.join(' | ')}"
  end
end
