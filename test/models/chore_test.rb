require "test_helper"

class ChoreTest < ActiveSupport::TestCase
  include ActiveJob::TestHelper

  test "a repeating chore restarts from the day it was done" do
    chore = chores(:toilet)
    chore.complete!(users(:alice), on: Date.new(2026, 10, 20))
    assert_equal Date.new(2026, 10, 27), chore.reload.due_on
    assert_nil chore.done_at
    assert_equal 1, chore.completions.count
  end

  test "a weekday chore skips the weekend" do
    chore = Chore.create!(home: homes(:ours), title: "Take the kid to daycare", area: "Kids", due_on: Date.new(2026, 10, 24), repeat_unit: "weekday", effort: 1)
    assert_equal Date.new(2026, 10, 26), chore.due_on # created on a Saturday: starts on Monday
    chore.update!(due_on: Date.new(2026, 10, 23))
    chore.complete!(users(:alice), on: Date.new(2026, 10, 23)) # a Friday
    assert_equal Date.new(2026, 10, 26), chore.reload.due_on # Monday
    chore.complete!(users(:bob), on: Date.new(2026, 10, 26))
    assert_equal Date.new(2026, 10, 27), chore.reload.due_on
    chore.complete!(users(:bob), on: Date.new(2026, 10, 31)) # done late, on a Saturday
    assert_equal Date.new(2026, 11, 2), chore.reload.due_on
    assert_equal "Every weekday", chore.repeat_label
    assert_equal [ Date.new(2026, 11, 2), Date.new(2026, 11, 3) ], chore.occurrences(Date.new(2026, 11, 1)..Date.new(2026, 11, 3))
  end

  test "a fixed schedule keeps its calendar day, even when done late" do
    chore = chores(:rent)
    chore.update!(due_on: Date.new(2026, 10, 25))
    chore.complete!(users(:bob), on: Date.new(2026, 11, 28))
    assert_equal Date.new(2026, 12, 25), chore.reload.due_on
  end

  test "ticking yesterday's round of a fixed schedule late leaves today's on the board" do
    chore = Chore.create!(home: homes(:ours), title: "Walk the dog", area: "Kids", due_on: Date.new(2026, 11, 24), repeat_unit: "weekday", fixed_schedule: true)
    wednesday = Date.new(2026, 11, 25)
    chore.complete!(users(:alice), on: wednesday)
    assert_equal wednesday, chore.reload.due_on
    assert_not chore.resting?(wednesday)
    chore.complete!(users(:alice), on: wednesday)
    assert_equal Date.new(2026, 11, 26), chore.reload.due_on
  end

  test "a fixed schedule always moves on when ticked early or on the day" do
    { "day" => Date.new(2026, 11, 25), "weekday" => Date.new(2026, 11, 25), "week" => Date.new(2026, 12, 1),
      "month" => Date.new(2026, 12, 24), "year" => Date.new(2027, 11, 24) }.each do |unit, next_round|
      [ 0, 1, 40 ].each do |days_early|
        due = Date.new(2026, 11, 24)
        chore = Chore.new(due_on: due, repeat_unit: unit, fixed_schedule: true)
        assert_equal next_round, chore.next_due_after(due - days_early), "#{unit}, #{days_early} days early"
      end
    end
  end

  test "weekdays keep their rhythm without the fixed date box" do
    tuesday, wednesday, thursday, friday, monday = [ 24, 25, 26, 27, 30 ].map { |day| Date.new(2026, 11, day) }
    { [ tuesday, wednesday ] => wednesday, [ friday, thursday ] => monday, [ wednesday, wednesday ] => thursday }.each do |(due, ticked), next_round|
      chore = Chore.create!(home: homes(:ours), title: "Walk the dog", area: "Kids", due_on: due, repeat_unit: "weekday")
      chore.complete!(users(:alice), on: ticked)
      assert_equal next_round, chore.reload.due_on, "due #{due}, ticked #{ticked}"
    end
    daily = Chore.new(due_on: tuesday, repeat_unit: "day")
    assert_equal thursday, daily.next_due_after(wednesday)
  end

  test "a chore someone else has done can't become personal, one you did yourself or nobody did can" do
    stays = "Someone else has done this one, so it stays shared. Add a new private task instead."
    chore = chores(:toilet)
    chore.complete!(users(:alice))
    chore.complete!(users(:bob))
    assert_not chore.update(personal: true, assignee: users(:alice))
    assert_equal [ stays ], chore.errors[:personal]
    assert_equal [ stays ], chore.errors.full_messages
    assert_not chore.reload.personal

    chore.completions.where(user: users(:bob)).update_all(user_id: nil) # someone who left
    assert_not chore.update(personal: true, assignee: users(:alice))
    chore.reload.completions.where(user_id: nil).delete_all
    assert chore.update(personal: true, assignee: users(:alice))
    assert chores(:rent).update(personal: true, assignee: users(:alice))
  end

  test "a personal chore from before that rule can still be edited and done" do
    chore = chores(:toilet)
    chore.complete!(users(:bob))
    chore.update_columns(personal: true, assignee_id: users(:alice).id)
    assert chore.reload.update(title: "Still mine")
    assert chore.complete!(users(:alice))
  end

  test "a one-off chore is closed when done" do
    chore = chores(:gp)
    chore.complete!(users(:alice))
    assert chore.reload.done_at
    assert_not_includes Chore.pending, chore
  end

  test "completions keep the effort and planning flag" do
    chores(:rent).complete!(users(:bob))
    completion = Completion.last
    assert_equal 1, completion.effort
    assert completion.planning
  end

  test "buckets follow the due date" do
    today = Date.new(2026, 10, 16)
    chore = Chore.new(due_on: today - 1)
    assert_equal :overdue, chore.bucket(today)
    chore.due_on = today
    assert_equal :today, chore.bucket(today)
    chore.due_on = today + 6
    assert_equal :week, chore.bucket(today)
    chore.due_on = today + 7
    assert_equal :later, chore.bucket(today)
    chore.due_on = nil
    assert_equal :someday, chore.bucket(today)
  end

  test "a missed round does not hide today's, where the rounds are days on the calendar" do
    tuesday = Date.new(2026, 11, 24)
    days = { 0 => "Tue", 1 => "Wed", 4 => "Sat", 6 => "Mon", 7 => "next Tue" }
    today_on = lambda do |**attrs|
      chore = Chore.new(due_on: tuesday, **attrs)
      days.filter_map do |after, name|
        bucket = chore.bucket(tuesday + after)
        assert_includes %i[today overdue], bucket
        name if bucket == :today
      end
    end
    assert_equal days.values, today_on.call(repeat_unit: "day")
    assert_equal [ "Tue", "Sat", "Mon" ], today_on.call(repeat_unit: "day", repeat_every: 2)
    assert_equal [ "Tue", "Wed", "Mon", "next Tue" ], today_on.call(repeat_unit: "weekday")
    assert_equal [ "Tue", "next Tue" ], today_on.call(repeat_unit: "week", fixed_schedule: true)
    assert_equal [ "Tue" ], today_on.call(repeat_unit: "week")
    assert_equal [ "Tue" ], today_on.call(repeat_unit: "none")
    assert_equal [ "Tue" ], today_on.call(repeat_unit: "none", fixed_schedule: true)
  end

  test "only a one-off chore without a time can do without a date" do
    chore = chores(:gp)
    assert chore.update(due_on: nil)
    assert_not chore.update(due_time: "10:00")
    assert_equal [ "Due on is needed for a task that repeats or has a time" ], chore.errors.full_messages
    chore.reload
    Chore::REPEAT_UNITS.without("none").each do |unit|
      assert_not chore.update(repeat_unit: unit), unit
      assert chore.errors[:due_on].any?, unit
      chore.reload
    end
  end

  test "a chore without a date can be ticked and taken back" do
    chore = chores(:gp)
    chore.update!(due_on: nil)
    tick = chore.complete!(users(:bob))
    assert chore.reload.done_at
    assert_not chore.resting?
    assert chore.undo!(tick)
    assert_nil chore.reload.done_at
    assert_nil chore.due_on
  end

  test "taking the date and time off an appointment removes its calendar event" do
    chore = chores(:gp)
    chore.update!(due_time: "09:00")
    assert_enqueued_with(job: HouseholdCalendarJob, args: [ chore.id ]) { chore.update!(due_time: nil, due_on: nil) }
  end

  test "needs an area, keeps room names short, rejects an assignee that does not exist" do
    chore = Chore.new(title: "x", due_on: Date.current, area: "", room: "x" * 41, assignee_id: 0)
    assert_not chore.valid?
    assert chore.errors[:area].any?
    assert chore.errors[:room].any?
    assert chore.errors[:assignee].any?
  end

  test "area suggestions mix the defaults with what the household already uses" do
    Chore.create!(home: homes(:ours), title: "Wash the car", area: "Car", due_on: Date.current)
    assert_includes Chore.area_options, "Cleaning"
    assert_includes Chore.area_options, "Car"
    assert_equal Chore.area_options.uniq, Chore.area_options
    assert_includes Chore.room_options, "Bathroom"
  end

  test "repeat label" do
    assert_equal "Every week", chores(:toilet).repeat_label
    assert_equal "Once", chores(:gp).repeat_label
    assert_equal "Every 2 weeks", Chore.new(repeat_unit: "week", repeat_every: 2).repeat_label
  end

  test "occurrences list the due date and the coming repeats in range" do
    chore = chores(:toilet)
    chore.update!(due_on: Date.new(2026, 10, 20))
    assert_equal [ Date.new(2026, 10, 20), Date.new(2026, 10, 27) ], chore.occurrences(Date.new(2026, 10, 19)..Date.new(2026, 11, 2))
    assert_equal [ Date.new(2026, 10, 27) ], chore.occurrences(Date.new(2026, 10, 21)..Date.new(2026, 10, 30))
    assert_equal [ Date.new(2026, 10, 20) ], chore.occurrences(Date.new(2026, 10, 20)...Date.new(2026, 10, 27))
    assert_equal [], chores(:gp).occurrences((chores(:gp).due_on + 1)..(chores(:gp).due_on + 30))
  end

  test "due times are stored as HH:MM and checked" do
    chore = chores(:gp)
    chore.update!(due_time: " 9:30 ")
    assert_equal "09:30", chore.due_time
    chore.update!(due_time: "14:05:00")
    assert_equal "14:05", chore.due_time
    chore.update!(due_time: "")
    assert_nil chore.due_time
    assert_not chore.update(due_time: "25:00")
    assert_not chore.update(due_time: "noon")
    assert_not chore.update(due_time: "7:05pm")
  end

  test "done sentences read naturally, and quote titles that don't start with a known verb" do
    sentence = ->(title) { Chore.new(title: title).done_sentence("Matthieu") }
    assert_equal "Matthieu emptied the dishwasher", sentence.("Empty the dishwasher")
    assert_equal "Matthieu took out the bins", sentence.("Take out the bins")
    assert_equal "Matthieu tidied the hall", sentence.("tidy the hall")
    assert_equal "Matthieu prepared lunch boxes", sentence.("Prepare lunch boxes")
    assert_equal "Matthieu paid", sentence.("Pay")
    assert_equal "Matthieu finished “Groceries”", sentence.("Groceries")
  end

  test "timed chores sync to the calendar when their details change" do
    chore = chores(:gp)
    assert_no_enqueued_jobs(only: HouseholdCalendarJob) { chore.update!(title: "Find a doctor") }
    assert_enqueued_with(job: HouseholdCalendarJob, args: [ chore.id ]) { chore.update!(due_time: "09:00") }
    assert_enqueued_with(job: HouseholdCalendarJob, args: [ chore.id ]) { chore.update!(due_on: chore.due_on + 1) }
    assert_enqueued_with(job: HouseholdCalendarJob, args: [ chore.id ]) { chore.update!(due_time: nil) }
  end

  test "finishing a one-off appointment keeps its calendar event" do
    chore = chores(:gp)
    chore.update!(due_time: "09:00")
    assert_no_enqueued_jobs(only: HouseholdCalendarJob) { chore.complete!(users(:alice)) }
  end

  test "deleting a timed chore removes its calendar event" do
    chore = chores(:gp)
    chore.update!(due_time: "09:00")
    assert_enqueued_with(job: HouseholdCalendarJob, args: [ chore.id ]) { chore.destroy! }
  end

  test "a personal chore needs an owner and is hidden from the other member" do
    chore = chores(:gp)
    assert_not chore.update(personal: true, assignee: nil)
    chore.update!(personal: true, assignee: users(:bob))
    assert_includes Chore.visible_to(users(:bob)), chore
    assert_not_includes Chore.visible_to(users(:alice)), chore
    assert_includes Chore.visible_to(users(:alice)), chores(:toilet)
    assert_empty chore.audience(except: users(:bob))
  end

  test "complete! returns the new tick and undo! says whether the chore came back" do
    chore = chores(:toilet)
    older = chore.complete!(users(:alice))
    latest = chore.complete!(users(:bob))
    assert_equal [ users(:alice), users(:bob) ], [ older.user, latest.user ]
    assert_not chore.undo!(older)
    assert chore.undo!(latest)
  end

  test "a taken repeating chore is up for grabs again after Done, whoever ticks it, and undo gives it back" do
    chore = chores(:toilet)
    chore.update!(assignee: users(:alice), taken: true)
    tick = chore.complete!(users(:bob))
    assert_nil chore.reload.assignee
    assert_not chore.taken
    assert chore.undo!(tick)
    assert_equal [ users(:alice), true, Date.current ], [ chore.reload.assignee, chore.taken, chore.due_on ]
    chore.complete!(users(:alice))
    assert_nil chore.reload.assignee
  end

  test "a chore given on purpose keeps its owner after Done and after undo" do
    chore = chores(:toilet)
    chore.update!(assignee: users(:alice))
    tick = chore.complete!(users(:alice))
    assert_equal users(:alice), chore.reload.assignee
    chore.undo!(tick)
    assert_equal [ users(:alice), false ], [ chore.reload.assignee, chore.taken ]
  end

  test "undo does not take the chore from someone who has it by now, or give it to someone who left" do
    chore = chores(:toilet)
    chore.update!(assignee: users(:alice), taken: true)
    tick = chore.complete!(users(:alice))
    chore.update!(assignee: users(:bob), taken: true)
    assert chore.undo!(tick)
    assert_equal [ users(:bob), true ], [ chore.reload.assignee, chore.taken ]

    chore.update!(assignee: nil)
    chore.update!(assignee: users(:alice), taken: true)
    tick = chore.complete!(users(:alice))
    users(:alice).update!(home: nil)
    assert Chore.find(chore.id).undo!(Completion.find(tick.id))
    assert_nil chore.reload.assignee
  end

  test "giving, releasing or making it personal ends a claim; other edits don't" do
    chore = chores(:toilet)
    chore.update!(assignee: users(:alice), taken: true)
    chore.update!(title: "Clean both toilets")
    assert chore.taken
    chore.update!(assignee: users(:bob))
    assert_not chore.taken
    chore.update!(assignee: nil)
    chore.update!(assignee: users(:alice), taken: true)
    chore.update!(personal: true)
    assert_not chore.taken
    chore.complete!(users(:alice))
    assert_equal users(:alice), chore.reload.assignee
  end

  test "a taken one-off chore stays with its owner when done" do
    chore = chores(:gp)
    chore.update!(assignee: nil)
    chore.update!(assignee: users(:alice), taken: true)
    tick = chore.complete!(users(:alice))
    assert_equal users(:alice), chore.reload.assignee
    chore.undo!(tick)
    assert_equal [ users(:alice), true ], [ chore.reload.assignee, chore.taken ]
  end

  test "editing a resting chore brings it back on the board" do
    chore = chores(:toilet)
    chore.complete!(users(:alice))
    assert chore.reload.resting?
    travel 2.seconds do
      chore.update!(due_on: Date.current + 2)
      assert_not chore.reload.resting?
    end
  end
end
