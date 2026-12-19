require "application_system_test_case"
require_relative "../support/household_system_helper"

# Real push needs Google's or Apple's servers, so the browser's own side of the
# subscription is played by a small stand-in.
class HouseholdSignoutTest < ApplicationSystemTestCase
  include HouseholdSystemHelper

  ENDPOINT = "https://push.example.com/this-phone"
  STAND_IN = <<~JS
    navigator.serviceWorker.getRegistration = async () => ({ pushManager: { getSubscription: async () =>
      localStorage.getItem("unsubscribed") ? null : { endpoint: "#{ENDPOINT}", toJSON: () => ({ endpoint: "#{ENDPOINT}", keys: { p256dh: "fresh", auth: "a" } }), unsubscribe: async () => localStorage.setItem("unsubscribed", "yes") } } })
  JS

  setup do
    @script = page.driver.browser.execute_cdp("Page.addScriptToEvaluateOnNewDocument", source: STAND_IN)["identifier"]
  end

  teardown do
    page.driver.browser.execute_cdp("Page.removeScriptToEvaluateOnNewDocument", identifier: @script)
  end

  test "a phone goes to whoever is signed in, on any page" do
    users(:bob).push_subscriptions.create!(endpoint: ENDPOINT, p256dh: "p", auth: "a")
    visit household_notes_url
    wait_until_saved_for(users(:alice))
  end

  test "signing out on the Profile page forgets this phone on the server and in the browser" do
    users(:alice).push_subscriptions.create!(endpoint: ENDPOINT, p256dh: "p", auth: "a")
    other = users(:alice).push_subscriptions.create!(endpoint: "https://push.example.com/other", p256dh: "p", auth: "a")
    visit household_profile_url
    assert_selector ".hh-profile-more input[name=endpoint][value='#{ENDPOINT}']", visible: :all

    wait_until_saved_for(users(:alice))

    within(".hh-profile-more") { click_on "Sign out" }
    assert_selector ".hh-login"
    assert_selector ".hh-flash", text: "Signed out."
    assert_equal [ other ], users(:alice).push_subscriptions.reload.to_a
    assert_equal "yes", page.evaluate_async_script(<<~JS)
      const done = arguments[0], poll = () => localStorage.getItem("unsubscribed") ? done("yes") : setTimeout(poll, 20)
      poll()
    JS
  end

  private

  # The page saves in the background, with nothing to see on the screen.
  def wait_until_saved_for(user)
    Timeout.timeout(10) { sleep 0.02 until PushSubscription.uncached { user.push_subscriptions.exists?(endpoint: ENDPOINT, p256dh: "fresh") } }
  end
end
