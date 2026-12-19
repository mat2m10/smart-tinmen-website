# Signs in to the household app in a browser the size of a phone.
module HouseholdSystemHelper
  extend ActiveSupport::Concern

  included do
    # Its own name, or it shares the browser (and its options) of the other system tests.
    driven_by :selenium, using: :headless_chrome, options: { name: :household_phone } do |options|
      # A pretend microphone, so a voice note can be recorded without asking.
      options.add_argument("--use-fake-device-for-media-stream")
      options.add_argument("--use-fake-ui-for-media-stream")
    end

    setup do
      @old_emails = ENV["HOUSEHOLD_EMAILS"]
      ENV["HOUSEHOLD_EMAILS"] = "alice@example.com"
      OmniAuth.config.test_mode = true
      OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice@example.com", info: { email: "alice@example.com", first_name: "Alice" })
      phone(390, 844)
      visit "/auth/google_oauth2/callback"
      assert_selector ".hh-appbar"
    end

    teardown do
      page.driver.browser.execute_cdp("Emulation.clearDeviceMetricsOverride")
      ENV["HOUSEHOLD_EMAILS"] = @old_emails
      OmniAuth.config.mock_auth[:google_oauth2] = nil
      OmniAuth.config.test_mode = false
    end
  end

  private

  def phone(width, height)
    page.driver.browser.execute_cdp("Emulation.setDeviceMetricsOverride", width: width, height: height, deviceScaleFactor: 1, mobile: true)
  end

  def scroll_y
    page.evaluate_script("Math.round(window.scrollY)")
  end

  # Edges of an element on the screen: left, top, right, bottom.
  def edges(selector)
    page.evaluate_script("(r => [r.left, r.top, r.right, r.bottom])(document.querySelector(#{selector.to_json}).getBoundingClientRect())")
  end
end
