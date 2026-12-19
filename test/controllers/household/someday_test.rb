require "test_helper"

# One tap takes the date off an overdue one-off chore, and Undo puts it back.
class Household::SomedayTest < ActionDispatch::IntegrationTest
  include ActiveJob::TestHelper

  setup do
    @old_emails = ENV["HOUSEHOLD_EMAILS"]
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com,bob@example.com"
    OmniAuth.config.test_mode = true
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice", info: { email: "alice@example.com", first_name: "Test" })
    get "/auth/google_oauth2/callback"
    @chore = overdue("Sort the attic")
  end

  teardown do
    ENV["HOUSEHOLD_EMAILS"] = @old_emails
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  def overdue(title, **extra)
    homes(:ours).chores.create!(title: title, area: "Admin", due_on: Date.current - 40, assignee: users(:bob), **extra)
  end

  test "the date goes, the owner and the filter stay, nobody is told, and Undo brings the date back" do
    old_date = @chore.due_on
    assert_no_enqueued_jobs(only: HouseholdPushJob) { post someday_household_chore_path(@chore, show: "mine") }
    assert_redirected_to household_root_path(show: "mine")
    assert_equal [ nil, users(:bob) ], [ @chore.reload.due_on, @chore.assignee ]
    assert_equal [ "chore_edited", users(:alice) ], Event.last.slice(:action, :user).values

    follow_redirect!
    undo = someday_household_chore_path(@chore, due_on: old_date.iso8601, show: "mine")
    assert_select ".hh-flash--notice", /Moved to Someday: Sort the attic/
    assert_select ".hh-flash--notice form[action=?]", undo
    delete undo
    assert_redirected_to household_root_path(show: "mine")
    assert_equal "Date is back: Sort the attic", flash[:notice]
    assert_equal [ old_date, users(:bob) ], [ @chore.reload.due_on, @chore.assignee ]
  end

  test "only overdue one-off chores without a time have the button, and the server agrees" do
    others = [ overdue("Weekly", repeat_unit: "week"), overdue("Timed", due_time: "10:00"), overdue("Today").tap { |c| c.update!(due_on: Date.current) },
               overdue("Next week").tap { |c| c.update!(due_on: Date.current + 7) }, overdue("Undated").tap { |c| c.update!(due_on: nil) } ]
    get household_root_path
    assert_select "form[action=?] button", someday_household_chore_path(@chore, show: "all"), text: "Someday"
    others.each do |chore|
      assert_select "form[action=?]", someday_household_chore_path(chore, show: "all"), 0, chore.title
      assert_no_changes(-> { chore.reload.due_on }) { post someday_household_chore_path(chore) }
      assert_equal "Nothing changed: #{chore.title}", flash[:notice]
      assert_nil flash[:undo_someday]
    end
  end

  test "a deleted, a finished, another home's and the other's personal chore are refused" do
    ticked = overdue("Ticked")
    ticked.complete!(users(:bob))
    deleted = overdue("Deleted")
    deleted.complete!(users(:bob))
    deleted.remove!
    elsewhere = Home.create!(name: "Theirs").chores.create!(title: "Elsewhere", area: "Admin", due_on: Date.current - 3)
    personal = overdue("Private", personal: true)

    { ticked => :see_other, deleted => :not_found, elsewhere => :not_found, personal => :not_found }.each do |chore, status|
      assert_no_changes -> { chore.reload.due_on } do
        post someday_household_chore_path(chore)
        assert_response status
        delete someday_household_chore_path(chore, due_on: Date.current.iso8601)
        assert_response status
      end
    end

    personal.update!(assignee: users(:alice))
    post someday_household_chore_path(personal)
    assert_equal "No date any more: Private", flash[:notice]
    assert_nil personal.reload.due_on
  end

  test "Undo leaves a date picked since then alone, and ignores nonsense" do
    post someday_household_chore_path(@chore)
    [ nil, "soon" ].each { |date| delete someday_household_chore_path(@chore, due_on: date) }
    assert_nil @chore.reload.due_on
    @chore.update!(due_on: Date.current + 3)
    delete someday_household_chore_path(@chore, due_on: (Date.current - 40).iso8601)
    assert_equal Date.current + 3, @chore.reload.due_on
    assert_equal "Nothing changed: Sort the attic", flash[:notice]
  end
end
