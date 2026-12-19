require "test_helper"

class Household::MorningReminderTest < ActiveSupport::TestCase
  ENV_KEYS = %w[VAPID_PUBLIC_KEY VAPID_PRIVATE_KEY HOUSEHOLD_REMINDERS].freeze

  setup do
    @old = ENV.to_h.slice(*ENV_KEYS)
    keys = WebPush.generate_key
    ENV["VAPID_PUBLIC_KEY"], ENV["VAPID_PRIVATE_KEY"] = keys.public_key, keys.private_key
    ENV.delete("HOUSEHOLD_REMINDERS")
    @sent = sent = []
    @original = WebPush.method(:payload_send)
    WebPush.define_singleton_method(:payload_send) { |**args| sent << [ args[:endpoint], JSON.parse(args[:message]) ] }

    Chore.delete_all
    [ users(:alice), users(:bob) ].each do |user|
      user.push_subscriptions.create!(endpoint: "https://push.example.com/#{user.name}", p256dh: "p", auth: "a")
      user.update_columns(morning_reminder: true)
    end
    @day = Date.new(2027, 1, 12)
  end

  teardown do
    WebPush.define_singleton_method(:payload_send, @original)
    ENV_KEYS.each { |key| ENV[key] = @old[key] }
  end

  def chore(title, **attrs)
    Chore.create!(home: homes(:ours), title: title, area: "Admin", due_on: @day, **attrs)
  end

  def run_at(time)
    travel_to(time) { Household::MorningReminder.run }
  end

  def morning(hour = 8, minute = 0) = Time.zone.local(@day.year, @day.month, @day.day, hour, minute)

  def message_for(user)
    @sent.filter_map { |endpoint, message| message if endpoint.end_with?("/#{user.name}") }.sole
  end

  test "each person gets one push with their own chores of the day and what is up for grabs" do
    chore("Water the plants")
    chore("Dentist", due_time: "14:30", assignee: users(:alice))
    chore("Call the bank", assignee: users(:bob))
    assert_equal 2, run_at(morning)
    assert_equal 0, run_at(morning(8, 1))
    assert_equal 0, run_at(morning(10, 59))
    assert_equal 2, @sent.size

    alice = message_for(users(:alice))
    assert_equal [ "Today: 2 chores", "14:30 Dentist\nWater the plants (up for grabs)" ], [ alice["title"], alice["options"]["body"] ]
    assert_equal "/household", alice["options"]["data"]["path"]
    assert_equal "Call the bank\nWater the plants (up for grabs)", message_for(users(:bob))["options"]["body"]

    chore("Next day", due_on: @day + 1)
    assert_equal 2, run_at(morning + 1.day)
  end

  test "only between 8 and 11 in Amsterdam, also on the days the clock changes" do
    chore("Water the plants")
    [ morning(0), morning(7, 59), morning(11), morning(23, 59) ].each { |time| assert_equal 0, run_at(time), time }
    assert_equal 2, run_at(morning(10, 59)) # catching up after a restart

    # 8:00 is 6:00 UTC once summer time starts, and 7:00 UTC once it ends.
    { Date.new(2027, 3, 28) => 6, Date.new(2027, 10, 31) => 7 }.each do |day, utc_hour|
      chore("On #{day}", due_on: day)
      eight = Time.utc(day.year, day.month, day.day, utc_hour)
      assert_equal 0, run_at(eight - 1.minute), day
      assert_equal 2, run_at(eight), day
      assert_equal 0, run_at(eight + 1.hour), day
    end
  end

  test "nothing due means no push, and a chore added later that morning does not bring one" do
    chore("Late", due_on: @day - 1, assignee: users(:alice))
    chore("Tomorrow", due_on: @day + 1, assignee: users(:alice))
    chore("Someday", due_on: nil, assignee: users(:alice))
    chore("Already done", done_at: morning(6), assignee: users(:alice))
    chore("Deleted", deleted_at: morning(6), done_at: morning(6))
    assert_equal 0, run_at(morning)
    chore("Just added")
    assert_equal 0, run_at(morning(9))
    assert_empty @sent
  end

  test "a missed weekday round does not silence the next one, and stays quiet on a day without a round" do
    chore("School run", due_on: Date.new(2026, 11, 24), repeat_unit: "weekday")
    chore("Missed once", due_on: Date.new(2026, 11, 24))
    { Date.new(2026, 11, 25) => 2, Date.new(2026, 11, 28) => 0, Date.new(2026, 11, 30) => 2 }.each do |day, people|
      User.update_all(last_reminded_on: nil)
      assert_equal people, run_at(Time.zone.local(day.year, day.month, day.day, 8)), day
    end
    assert_equal [ "School run (up for grabs)" ], @sent.map { |_, message| message["options"]["body"] }.uniq
  end

  test "a chore counts only while it has a date" do
    chore("No date", due_on: nil)
    dated = chore("Had a date")
    dated.update!(due_on: nil)
    assert_equal 0, run_at(morning)
    User.update_all(last_reminded_on: nil)
    dated.update!(due_on: @day)
    assert_equal 2, run_at(morning)
    assert_equal "Had a date (up for grabs)", message_for(users(:bob))["options"]["body"]
  end

  test "a personal chore reaches only its owner, and another home's chores reach no one here" do
    chore("Secret", assignee: users(:bob), personal: true)
    Chore.create!(home: Home.create!(name: "Next door"), title: "Their chore", area: "Admin", due_on: @day)
    assert_equal 1, run_at(morning)
    assert_equal "Secret", message_for(users(:bob))["options"]["body"]
  end

  test "only people who turned it on, have a phone registered and live in a home" do
    chore("Water the plants")
    users(:alice).update_columns(morning_reminder: false)
    users(:bob).push_subscriptions.delete_all
    User.create!(email: "dave@example.com", name: "Dave", morning_reminder: true).push_subscriptions.create!(endpoint: "https://push.example.com/Dave", p256dh: "p", auth: "a")
    assert_equal 0, run_at(morning)
    assert_empty @sent
    # Without a phone the day is not used up.
    assert_nil users(:bob).reload.last_reminded_on
  end

  test "turned on during the day it starts the next morning, turned on before 8 it starts today" do
    chore("Water the plants")
    chore("Water them again", due_on: @day + 1)
    User.update_all(morning_reminder: false)
    travel_to(morning(7)) { users(:alice).reload.update!(morning_reminder: true) }
    travel_to(morning(9)) { users(:bob).reload.update!(morning_reminder: true) }
    assert_equal 1, run_at(morning(9, 1))
    assert message_for(users(:alice))
    @sent.clear
    assert_equal 2, run_at(morning + 1.day)
  end

  test "a first phone registered during the day starts the next morning, a second one changes nothing" do
    chore("Water the plants")
    chore("Water them again", due_on: @day + 1)
    users(:bob).push_subscriptions.delete_all
    travel_to(morning(9)) do
      [ users(:alice), users(:bob) ].each { |user| user.push_subscriptions.create!(endpoint: "https://push.example.com/new/#{user.name}", p256dh: "p", auth: "a") }
    end
    assert_equal 1, run_at(morning(9, 1))
    assert_equal [ users(:alice).name ] * 2, @sent.map { |endpoint, _| endpoint.split("/").last }
    assert_equal 2, run_at(morning + 1.day)
  end

  test "a first phone registered before 8 gets that day's reminder" do
    chore("Water the plants")
    PushSubscription.delete_all
    travel_to(morning(7)) { users(:bob).push_subscriptions.create!(endpoint: "https://push.example.com/Bob", p256dh: "p", auth: "a") }
    assert_equal 1, run_at(morning)
  end

  test "the reminder waits less long for a phone that is off than other messages" do
    chore("Water the plants")
    ttls = []
    WebPush.define_singleton_method(:payload_send) { |**args| ttls << args[:ttl] }
    run_at(morning)
    PushSubscription.notify(User.where(id: users(:alice)), title: "Hi", body: "there")
    assert_equal [ 3.hours.to_i, 3.hours.to_i, 12.hours.to_i ], ttls
  end

  test "a long day is cut short" do
    6.times { |i| chore("Chore #{i} #{"with a long title " * 5}", assignee: users(:alice)) }
    run_at(morning)
    body = message_for(users(:alice))["options"]["body"]
    assert_equal 5, body.lines.size
    assert body.end_with?("\nand 2 more"), body
  end

  test "HOUSEHOLD_REMINDERS=off stops it and leaves the day unused" do
    chore("Water the plants")
    %w[off OFF false 0].each do |value|
      ENV["HOUSEHOLD_REMINDERS"] = value
      assert_equal 0, run_at(morning), value
    end
    ENV["HOUSEHOLD_REMINDERS"] = "on"
    assert_equal 2, run_at(morning(8, 5))
  end

  test "a phone that can't be reached does not bring a second try" do
    chore("Water the plants")
    WebPush.define_singleton_method(:payload_send) { |**| raise SocketError, "no network" }
    assert_equal 0, run_at(morning)
    sent = @sent
    WebPush.define_singleton_method(:payload_send) { |**args| sent << args }
    assert_equal 0, run_at(morning(8, 1))
    assert_empty @sent
  end
end
