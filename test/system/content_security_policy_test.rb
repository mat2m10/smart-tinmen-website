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

  test "the privacy page renders without CSP violations" do
    visit privacy_url
    assert_selector "h1", text: "Privacy"
    assert_no_csp_violations
  end

  test "a case-study page renders without CSP violations" do
    study = CaseStudy.all.first
    visit work_url(study)
    assert_selector "h1", text: study.title
    assert_no_csp_violations
  end

  test "the page for an old browser is styled under the CSP" do
    page.driver.browser.execute_cdp("Network.setUserAgentOverride", userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/80.0.3987.100 Safari/537.36")
    visit root_url
    assert_selector "h1", text: "Your browser is too old for this site"
    assert_equal "10px", page.evaluate_script("getComputedStyle(document.querySelector('.button')).borderRadius")
    assert_no_csp_violations
  ensure
    page.driver.browser.execute_cdp("Network.setUserAgentOverride", userAgent: "")
  end

  test "the household app renders and runs its scripts without CSP violations" do
    visit household_login_url
    assert_button "Sign in with Google"
    assert_no_csp_violations

    visit "/auth/google_oauth2/callback"
    assert_selector ".hh-appbar"
    assert_selector "body[data-controller~='badge']"
    [ household_agenda_url, household_notes_url, household_lists_url, household_completions_url, household_profile_url, household_root_url ].each do |url|
      visit url
      assert_selector ".hh-page"
      assert_no_csp_violations
    end
    assert icon_font_loaded?, "the Material Symbols icon font did not load under the CSP"
    click_on "Agenda" # a Turbo visit keeps the same nonce and the importmap
    assert_selector "nav a[aria-current='page']", text: "Agenda"
    assert_no_csp_violations
  end

  private

  # The icons are ligatures: with the font, "logout" is one square glyph;
  # without it (blocked by the CSP) it is the word, several times wider.
  def icon_font_loaded?
    page.evaluate_async_script(<<~JS)
      const done = arguments[arguments.length - 1]
      document.fonts.ready.then(() => {
        const icon = document.querySelector(".hh-signout .ms").getBoundingClientRect()
        done(icon.width > 0 && icon.width < 1.5 * icon.height)
      })
    JS
  end

  def assert_no_csp_violations
    messages = page.driver.browser.logs.get(:browser).map(&:message)
    violations = messages.grep(/Content.Security.Policy|Refused to/i)
    assert_empty violations, "CSP violations on #{page.current_url}: #{violations.join(' | ')}"
  end
end
