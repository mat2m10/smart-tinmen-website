require "application_system_test_case"

# The four client counter keys (ST-16) fire from the real home page, under the
# real CSP, without cookies. The Field Lab sow counts once per page load, and
# only when a weed was actually planted.
class ClickCountTest < ApplicationSystemTestCase
  driven_by :selenium, using: :headless_chrome, screen_size: [ 1400, 1400 ] do |options|
    options.add_option("goog:loggingPrefs", { browser: "ALL" })
  end

  setup { CountsController::RATE_LIMIT_STORE.clear }

  test "each counted click posts its key once, with no cookie and no CSP violation" do
    cookies_sent = []
    subscriber = ActiveSupport::Notifications.subscribe("process_action.action_controller") do |*, payload|
      cookies_sent << payload[:request].headers["HTTP_COOKIE"] if payload[:controller] == "CountsController"
    end

    visit root_url
    assert_selector "#field-lab [data-field-lab-ready]"
    assert_equal "", page.evaluate_script("document.cookie"), "the site set a cookie"
    # A cookie the browser would send with credentials; the counter must not.
    page.execute_script("document.cookie = 'probe=1; path=/'")
    # Keep the mail link from leaving the page in the test browser (the click still bubbles).
    page.execute_script("document.addEventListener('click', e => { if (e.target.closest('a[href^=\"mailto:\"]')) e.preventDefault() })")

    click_on "Start a project"
    assert_count "start_project_click", 1

    find("#contact a.st-addr").click
    assert_count "mail_link_click", 1

    click_on "Copy address"
    assert_count "copy_address_click", 1

    within("#field-lab") do
      # A full field plants nothing, so nothing is counted.
      click_on "Pause"
      page.execute_script(<<~JS)
        const lab = Stimulus.getControllerForElementAndIdentifier(document.querySelector("[data-controller~='field-lab']"), "field-lab")
        while (lab.weeds.length < 45) lab.addWeed(60, 60)
      JS
      click_on "Sow 5 weeds"
      assert_text "Sowed 0 weeds: the field is full."
      sleep 0.5
      assert_nil DailyCount.find_by(key: "field_lab_sow"), "a full field counted a sow"

      click_on "Reset"
      assert_text "Field reset."
      click_on "Sow 5 weeds"
      assert_text "Sowed 5 weeds."
      click_on "Sow 5 weeds"
      find("canvas[data-action='click->field-lab#sow']").click
    end
    assert_count "field_lab_sow", 1
    sleep 0.5 # a second post would have arrived by now
    assert_equal 1, DailyCount.find_by(key: "field_lab_sow").count

    assert_equal 4, cookies_sent.size
    assert_equal [ nil ], cookies_sent.uniq, "a count request carried a Cookie header"
    violations = page.driver.browser.logs.get(:browser).map(&:message).grep(/Content.Security.Policy|Refused to/i)
    assert_empty violations
  ensure
    ActiveSupport::Notifications.unsubscribe(subscriber) if subscriber
  end

  private

  def assert_count(key, expected, timeout: 3)
    deadline = Time.current + timeout
    sleep 0.05 until DailyCount.find_by(key: key)&.count.to_i >= expected || Time.current > deadline
    assert_equal expected, DailyCount.find_by(key: key)&.count.to_i, "#{key} not counted"
  end
end
