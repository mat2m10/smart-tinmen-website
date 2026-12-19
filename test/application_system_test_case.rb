require "test_helper"
require "capybara/selenium/driver"

# Capybara 3.40.0 resets each session with Storage.clearDataForOrigin(origin: "*"),
# which Chrome 158+ rejects ("* is not a valid URL"), so every system test errors in
# teardown. Clear the cookies and the app's own storage instead: what one test leaves
# in localStorage would otherwise still be there in the next. Fixed upstream
# (teamcapybara/capybara, 2026-11-18) but not released yet: remove this shim once
# the Gemfile.lock has capybara > 3.40.0.
module ChromeWildcardOriginReset
  def execute_cdp(cmd, params = {})
    super
  rescue Selenium::WebDriver::Error::InvalidArgumentError
    raise unless cmd == "Storage.clearDataForOrigin" && params[:origin] == "*"

    super("Network.clearBrowserCookies")
    super(cmd, params.merge(origin: Capybara.current_session.server.base_url))
  end
end
Capybara::Selenium::Driver::ChromeDriver.prepend(ChromeWildcardOriginReset)

class ApplicationSystemTestCase < ActionDispatch::SystemTestCase
  driven_by :selenium, using: :headless_chrome, screen_size: [ 1400, 1400 ]
end
