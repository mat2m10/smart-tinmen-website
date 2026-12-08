require "application_system_test_case"

# The counter endpoint works from the real page under the real CSP
# (connect-src 'self'), with fetch and with sendBeacon, and sets no cookie.
class CounterTest < ApplicationSystemTestCase
  driven_by :selenium, using: :headless_chrome, screen_size: [ 1400, 1400 ] do |options|
    options.add_option("goog:loggingPrefs", { browser: "ALL" })
  end

  setup { CountsController::RATE_LIMIT_STORE.clear }

  test "the home page can count clicks without CSP violations or cookies" do
    visit root_url
    assert_selector "#field-lab [data-field-lab-ready]"

    status = page.evaluate_async_script(<<~JS)
      const done = arguments[arguments.length - 1]
      fetch("/count", { method: "POST", keepalive: true, headers: { "Content-Type": "application/json" },
                        body: JSON.stringify({ key: "start_project_click" }) })
        .then(r => done(r.status), e => done(String(e)))
    JS
    assert_equal 204, status

    assert page.evaluate_script(%(navigator.sendBeacon("/count", new URLSearchParams({ key: "copy_address_click" }))))
    assert_eventually { DailyCount.find_by(key: "copy_address_click")&.count == 1 }
    assert_equal 1, DailyCount.find_by(key: "start_project_click").count

    assert_equal "", page.evaluate_script("document.cookie")
    violations = page.driver.browser.logs.get(:browser).map(&:message).grep(/Content.Security.Policy|Refused to/i)
    assert_empty violations
  end

  private

  def assert_eventually(timeout: 3)
    deadline = Time.current + timeout
    sleep 0.05 until yield || Time.current > deadline
    assert yield
  end
end
