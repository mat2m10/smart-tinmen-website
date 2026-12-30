require "test_helper"
require_relative "../../support/database_lock_helper"

# During a deploy two web processes can overlap. Both look at the same moment,
# each on its own database connection, and one push goes out.
class Household::MorningReminderOverlapTest < ActiveSupport::TestCase
  include DatabaseLockHelper
  self.use_transactional_tests = false

  setup do
    @old = ENV.to_h.slice("VAPID_PUBLIC_KEY", "VAPID_PRIVATE_KEY")
    keys = WebPush.generate_key
    ENV["VAPID_PUBLIC_KEY"], ENV["VAPID_PRIVATE_KEY"] = keys.public_key, keys.private_key
    @sent = sent = Queue.new
    @original = WebPush.method(:payload_send)
    WebPush.define_singleton_method(:payload_send) { |**args| sent << args[:endpoint] }
    users(:alice).push_subscriptions.create!(endpoint: "https://push.example.com/overlap", p256dh: "p", auth: "a")
    users(:alice).update_columns(morning_reminder: true, last_reminded_on: nil)
  end

  teardown do
    WebPush.define_singleton_method(:payload_send, @original)
    %w[VAPID_PUBLIC_KEY VAPID_PRIVATE_KEY].each { |key| ENV[key] = @old[key] }
    PushSubscription.where(endpoint: "https://push.example.com/overlap").delete_all
    users(:alice).update_columns(morning_reminder: false, last_reminded_on: nil)
  end

  test "two processes at the same moment send one push" do
    # The toilet fixture is due on the day the fixtures were loaded, up for grabs.
    day = chores(:toilet).due_on
    travel_to Time.zone.local(day.year, day.month, day.day, 8) do
      # While this holds the person's row, both have found someone to remind.
      processes = users(:alice).with_lock do
        threads = Array.new(2) { Thread.new { Rails.application.executor.wrap { Household::MorningReminder.run } } }
        wait_for_blocked_connections(2)
        threads
      end
      assert_equal [ 0, 1 ], processes.map(&:value).sort
    end
    assert_equal 1, @sent.size
  end
end
