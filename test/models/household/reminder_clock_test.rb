require "test_helper"

class Household::ReminderClockTest < ActiveSupport::TestCase
  setup do
    @old = ENV["HOUSEHOLD_REMINDERS"]
    @original = Household::MorningReminder.method(:run)
  end

  teardown do
    ENV["HOUSEHOLD_REMINDERS"] = @old
    Household::MorningReminder.define_singleton_method(:run, @original)
  end

  test "an error is swallowed, so the clock goes on" do
    Household::MorningReminder.define_singleton_method(:run) { raise ActiveRecord::ConnectionNotEstablished, "database away" }
    assert_nothing_raised { Household::ReminderClock.tick }
  end

  test "switched off it starts no thread" do
    ENV["HOUSEHOLD_REMINDERS"] = "off"
    assert_nil Household::ReminderClock.start
  end

  test "it runs on its own thread and keeps going after an error" do
    ENV.delete("HOUSEHOLD_REMINDERS")
    calls = Queue.new
    Household::MorningReminder.define_singleton_method(:run) { calls << Thread.current.name; raise "first try fails" if calls.size == 1; 0 }
    interval = Household::ReminderClock::INTERVAL
    silence_warnings { Household::ReminderClock.const_set(:INTERVAL, 0.01) }
    thread = Household::ReminderClock.start
    assert_equal [ "household-reminders" ] * 3, Array.new(3) { calls.pop(timeout: 5) }
    assert thread.alive?
  ensure
    thread&.kill&.join
    silence_warnings { Household::ReminderClock.const_set(:INTERVAL, interval) }
  end
end
