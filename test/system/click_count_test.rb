require "application_system_test_case"

# The four client counter keys (ST-16) fire from the real home page, under the
# real CSP, without cookies. The Field Lab sow counts once per page load.
class ClickCountTest < ApplicationSystemTestCase
  driven_by :selenium, using: :headless_chrome, screen_size: [ 1400, 1400 ] do |options|
    options.add_option("goog:loggingPrefs", { browser: "ALL" })
  end

  setup { CountsController::RATE_LIMIT_STORE.clear }

  test "each counted click posts its key once, with no cookie and no CSP violation" do
    visit root_url
    assert_selector "#field-lab [data-field-lab-ready]"
    # Keep the mail link from leaving the page in the test browser (the click still bubbles).
    page.execute_script("document.addEventListener('click', e => { if (e.target.closest('a[href^=\"mailto:\"]')) e.preventDefault() })")

    click_on "Start a project"
    assert_count "start_project_click", 1

    find("#contact a.st-addr").click
    assert_count "mail_link_click", 1

    click_on "Copy address"
    assert_count "copy_address_click", 1

    within("#field-lab") do
      click_on "Sow 5 weeds"
      assert_text "Sowed"
      click_on "Sow 5 weeds"
      find("canvas[data-action='click->field-lab#sow']").click
    end
    assert_count "field_lab_sow", 1
    sleep 0.5 # a second post would have arrived by now
    assert_equal 1, DailyCount.find_by(key: "field_lab_sow").count

    assert_equal "", page.evaluate_script("document.cookie")
    violations = page.driver.browser.logs.get(:browser).map(&:message).grep(/Content.Security.Policy|Refused to/i)
    assert_empty violations
  end

  private

  def assert_count(key, expected, timeout: 3)
    deadline = Time.current + timeout
    sleep 0.05 until DailyCount.find_by(key: key)&.count.to_i >= expected || Time.current > deadline
    assert_equal expected, DailyCount.find_by(key: key)&.count.to_i, "#{key} not counted"
  end
end
