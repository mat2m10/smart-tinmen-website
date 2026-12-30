require "test_helper"

# "Add as done" on the add form: adds work you already did and ticks it for you.
class Household::AddAsDoneTest < ActionDispatch::IntegrationTest
  include ActiveJob::TestHelper

  setup do
    @old_emails = ENV["HOUSEHOLD_EMAILS"]
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com,bob@example.com"
    OmniAuth.config.test_mode = true
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice", info: { email: "alice@example.com", first_name: "Test" })
    get "/auth/google_oauth2/callback"
  end

  teardown do
    ENV["HOUSEHOLD_EMAILS"] = @old_emails
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  def form(**extra) = { title: "Mop the hall", who: "", due_on: "", area: "Cleaning", repeat_unit: "none", effort: "1", planning: "0", notes: "", **extra }
  def add(**extra) = post(household_chores_path, params: { chore: form(**extra) })
  def add_as_done(**extra) = post(household_chores_path, params: { chore: form(**extra), done: "1" })
  def chore = Chore.where(title: "Mop the hall").sole
  def pushes = enqueued_jobs.select { |job| job["job_class"] == "HouseholdPushJob" }.map { |job| job["arguments"].first(2) }

  test "a title is enough: one finished chore, one tick, one message, and a double tap changes nothing" do
    assert_difference -> { Chore.count } => 1, -> { Completion.count } => 1, -> { Event.count } => 2 do
      2.times do
        add_as_done
        assert_redirected_to household_root_path
        assert_equal "Done: Mop the hall", flash[:notice]
        assert_equal Completion.last.id, flash[:undo]
      end
    end
    assert_equal [ users(:alice), Date.current ], chore.completions.sole.slice(:user, :completed_on).values
    assert chore.done_at
    assert_equal [ [ [ users(:bob).id ], "Test mopped the hall" ] ], pushes

    follow_redirect!
    assert_select ".hh-chore-title", text: "Mop the hall", count: 0
    assert_select ".hh-flash--notice form[action=?]", household_completion_path(Completion.last, return_to: "board")
  end

  test "a private chore sends nothing, also when Add, Add as done and a double tap come together" do
    assert_difference -> { Chore.count } => 1, -> { Completion.count } => 1 do
      2.times { add(who: "just_me") }
      3.times { add_as_done(who: "just_me") }
    end
    assert_empty pushes
    assert_equal [ true, users(:alice) ], chore.slice(:personal, :assignee).values
    assert chore.done_at

    # The shared one with the same title is another chore.
    assert_difference(-> { Chore.count }) { add_as_done }
    assert_equal 1, pushes.size
  end

  test "Add followed by Add as done ticks the chore that was just added" do
    add
    add_as_done
    assert_equal 1, chore.completions.count
    assert_equal [ "Test added “Mop the hall”", "Test mopped the hall" ], pushes.map(&:last)
  end

  test "a repeating chore is ticked once and goes to its next date" do
    2.times { add_as_done(due_on: Date.current.iso8601, repeat_unit: "week", repeat_every: "1") }
    assert_equal [ 1, Date.current + 7, nil ], [ chore.completions.count, chore.due_on, chore.done_at ]
  end

  test "given to someone else it still counts for who tapped, with one message" do
    add_as_done(who: users(:bob).id)
    assert_equal users(:alice), chore.completions.sole.user
    assert_equal [ [ [ users(:bob).id ], "Test mopped the hall" ] ], pushes
  end

  test "after Undo, or two minutes later, it can be added as done again" do
    add_as_done
    delete household_completion_path(Completion.last)
    add_as_done
    assert_equal 1, chore.completions.count
    travel 3.minutes
    assert_difference(-> { Chore.count }) { add_as_done }
  end

  test "a wrong form adds and ticks nothing" do
    assert_no_difference([ -> { Chore.count }, -> { Completion.count } ]) { add_as_done(repeat_unit: "week", repeat_every: "1") }
    assert_response :unprocessable_entity
    assert_select "#chore_due_on_error"
    assert_empty pushes
  end

  test "only the add form has the button; Edit keeps Cancel" do
    get new_household_chore_path
    assert_select "button[name=done]", "Add as done"
    assert_select ".hh-form-actions a", 0
    get edit_household_chore_path(chores(:toilet))
    assert_select "button[name=done]", 0
    assert_select ".hh-form-actions a", "Cancel"
  end
end
