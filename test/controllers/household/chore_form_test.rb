require "test_helper"

# The add and edit form: who will do it, an optional date, and what folds away.
class Household::ChoreFormTest < ActionDispatch::IntegrationTest
  include ActiveJob::TestHelper

  setup do
    @old_emails = ENV["HOUSEHOLD_EMAILS"]
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com,bob@example.com"
    OmniAuth.config.test_mode = true
    sign_in("alice@example.com")
  end

  teardown do
    ENV["HOUSEHOLD_EMAILS"] = @old_emails
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  def sign_in(email)
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: email, info: { email: email, first_name: "Test" })
    get "/auth/google_oauth2/callback"
  end

  def who_options = css_select("input[name='chore[who]']").map { |radio| radio.parent.text.strip }
  def chosen = css_select("input[name='chore[who]'][checked]").map { |radio| radio.parent.text.strip }

  def assert_hidden_from_bob(title)
    sign_in("bob@example.com")
    [ household_root_path, household_agenda_path, household_completions_path, household_notes_path ].each do |path|
      get path
      assert_response :success
      assert_not_includes response.body, title
    end
  end

  test "a new chore starts without a date and for nobody, and a title is enough" do
    get new_household_chore_path
    assert_select "input[name='chore[due_on]']:not([value]):not([required])"
    assert_equal [ "Up for grabs", "Me", "Bob", "Private: only I see it" ], who_options
    assert_equal [ "Up for grabs" ], chosen
    assert_select "input[name='chore[personal]']", 0
    assert_select "details.hh-options:not([open])"

    post household_chores_path, params: { chore: { title: "Sort the photos", who: "", due_on: "", area: "Admin", repeat_unit: "none", effort: "1", planning: "0", notes: "" } }
    assert_equal "Added: Sort the photos. It is under Someday", flash[:notice]
    chore = Chore.find_by!(title: "Sort the photos")
    assert_equal [ nil, nil, false ], [ chore.due_on, chore.assignee, chore.personal ]
  end

  test "who sets the owner, also in a home with more than two" do
    carol = homes(:ours).users.create!(email: "carol@example.com", name: "Carol")
    get new_household_chore_path
    assert_equal [ "Up for grabs", "Me", "Bob", "Carol", "Private: only I see it" ], who_options

    post household_chores_path, params: { chore: { title: "Oil the hinges", area: "Admin", who: carol.id } }
    chore = Chore.find_by!(title: "Oil the hinges")
    assert_equal carol, chore.assignee
    get edit_household_chore_path(chore)
    assert_equal [ "Carol" ], chosen
    patch household_chore_path(chore), params: { chore: { who: "" } }
    assert_nil chore.reload.assignee
  end

  test "someone from another home can't be given a chore" do
    stranger = Home.create!(name: "Theirs").users.create!(email: "dan@example.com", name: "Dan")
    assert_no_difference -> { Chore.count } do
      post household_chores_path, params: { chore: { title: "Oil the hinges", area: "Admin", who: stranger.id } }
    end
    assert_response :unprocessable_entity
    assert_select "#chore_assignee_error", /not in this household/
  end

  test "Private on a new chore sends nothing and the other never sees it" do
    assert_no_enqueued_jobs(only: HouseholdPushJob) do
      post household_chores_path, params: { chore: { title: "Plan the surprise", area: "Admin", who: "just_me", due_on: Date.current } }
    end
    chore = Chore.find_by!(title: "Plan the surprise")
    assert_equal [ true, users(:alice) ], [ chore.personal, chore.assignee ]
    get edit_household_chore_path(chore)
    assert_equal [ "Private: only I see it" ], chosen

    assert_hidden_from_bob("Plan the surprise")
    get edit_household_chore_path(chore)
    assert_response :not_found
  end

  test "switching a chore to Private sends nothing and hides it from the other, with its ticks and remarks" do
    [ nil, users(:alice) ].each_with_index do |owner, i|
      sign_in("alice@example.com")
      title = "Plan the surprise #{i}"
      chore = homes(:ours).chores.create!(title: title, area: "Admin", due_on: Date.current, repeat_unit: "week", assignee: owner)
      chore.complete!(users(:alice))
      homes(:ours).notes.create!(chore: chore, user: users(:alice), body: "About #{title}")
      assert_no_enqueued_jobs(only: HouseholdPushJob) do
        patch household_chore_path(chore), params: { chore: { who: "just_me" } }
      end
      assert_equal [ true, users(:alice) ], [ chore.reload.personal, chore.assignee ]
      assert_hidden_from_bob(title)
    end
  end

  test "Private is not offered on someone else's chore, and the server refuses it too" do
    chore = chores(:gp)
    get edit_household_chore_path(chore)
    assert_equal [ "Up for grabs", "Me", "Bob" ], who_options

    assert_no_enqueued_jobs(only: HouseholdPushJob) { patch household_chore_path(chore), params: { chore: { who: "just_me" } } }
    assert_response :unprocessable_entity
    assert_select "#chore_base_error[role=alert]", /Only your own chores/
    assert_select "[role=radiogroup][aria-invalid=true][aria-describedby=chore_base_error] input[checked][autofocus]", 1
    assert_equal [ "Bob" ], chosen
    assert_equal [ false, users(:bob) ], [ chore.reload.personal, chore.assignee ]
  end

  test "a personal chore can be handed to the other, who then hears about it" do
    chore = homes(:ours).chores.create!(title: "Wrap the present", area: "Admin", assignee: users(:alice), personal: true)
    assert_enqueued_with(job: HouseholdPushJob, args: [ [ users(:bob).id ], "Test gave you “Wrap the present”", "", household_root_path ]) do
      patch household_chore_path(chore), params: { chore: { who: users(:bob).id } }
    end
    assert_equal [ false, users(:bob) ], [ chore.reload.personal, chore.assignee ]
  end

  test "a repeat or a time without a date is explained at the date, with the options open" do
    [ { repeat_unit: "week", repeat_every: 1 }, { repeat_unit: "none", due_time: "10:00" } ].each do |extra|
      assert_no_difference(-> { Chore.count }) { post household_chores_path, params: { chore: { title: "x", area: "Admin", due_on: "" }.merge(extra) } }
      assert_response :unprocessable_entity
      assert_select "#chore_due_on_error", "A date is needed for a task that repeats or has a time"
      assert_select "input[name='chore[due_on]'][aria-invalid=true][aria-describedby=chore_due_on_error][autofocus]"
      assert_select "details.hh-options[open]"
    end
  end

  test "an error in a folded field opens the options" do
    post household_chores_path, params: { chore: { title: "x", area: "Admin", room: "r" * 41 } }
    assert_select "details.hh-options[open] #chore_room_error", /too long/
    post household_chores_path, params: { chore: { title: "x", area: "Admin", effort: 1, due_on: Date.current, repeat_unit: "day", repeat_every: 0 } }
    assert_select "details.hh-options[open] fieldset:not([disabled]) #chore_repeat_every_error"
  end

  test "an unreadable answer to who is refused instead of sharing the chore" do
    [ { who: [ "just_me" ] }, { who: { a: "just_me" } }, { who: "justme" }, { who: "1x" }, { personal: [ "1" ] }, { assignee_id: [ "1" ] } ].each do |extra|
      assert_no_enqueued_jobs(only: HouseholdPushJob) do
        assert_no_difference(-> { Chore.count }) { post household_chores_path, params: { chore: { title: "x", area: "Admin" }.merge(extra) } }
      end
      assert_response :bad_request, extra.inspect
      assert_no_changes(-> { chores(:toilet).reload.attributes }) { patch household_chore_path(chores(:toilet)), params: { chore: { title: "y" }.merge(extra) } }
      assert_response :bad_request
    end
  end

  test "an owner who left the home shows as up for grabs, and the form saves" do
    chore = chores(:gp)
    users(:bob).update!(home: nil)
    get edit_household_chore_path(chore)
    assert_equal [ "Up for grabs" ], chosen
    patch household_chore_path(chore), params: { chore: { who: "", title: "Find a new GP" } }
    assert_equal [ "Find a new GP", nil ], chore.reload.slice(:title, :assignee).values
  end

  test "the options are open on Edit only when one of them is set" do
    plain = homes(:ours).chores.create!(title: "Plain", area: "Admin", due_on: Date.current)
    get edit_household_chore_path(plain)
    assert_select "details.hh-options:not([open])"
    assert_select "fieldset[hidden][disabled] input[name='chore[repeat_every]']"

    [ { room: "Kitchen" }, { due_time: "10:00" }, { repeat_unit: "week" }, { effort: 2 }, { planning: true }, { notes: "Use the blue brush" } ].each do |extra|
      get edit_household_chore_path(homes(:ours).chores.create!(title: "Set", area: "Admin", due_on: Date.current, **extra))
      assert_select "details.hh-options[open]", 1, extra.inspect
    end
    get edit_household_chore_path(chores(:toilet))
    assert_select "fieldset:not([disabled]) input[name='chore[repeat_every]']"
  end

  test "the box for a new category shows only when no chip fits" do
    get new_household_chore_path
    assert_select "[data-choice-target=box][hidden] input[name='chore[area]']"
    assert_select "button[aria-pressed=true]", text: "Home & repairs"
    get new_household_chore_path(area: "Garden")
    assert_select "[data-choice-target=box]:not([hidden]) input[name='chore[area]'][value=Garden]"
    assert_select "button[aria-pressed=true]", text: "Other"
  end
end
