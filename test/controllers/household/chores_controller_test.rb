require "test_helper"

class Household::ChoresControllerTest < ActionDispatch::IntegrationTest
  include ActiveJob::TestHelper

  setup do
    @old = ENV["HOUSEHOLD_EMAILS"]
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com,bob@example.com"
    OmniAuth.config.test_mode = true
  end

  teardown do
    ENV["HOUSEHOLD_EMAILS"] = @old
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  def sign_in(email)
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: email, info: { email: email, first_name: "Test" })
    get "/auth/google_oauth2/callback"
  end

  test "signed-out visitors are sent to the login page, which stays out of search" do
    get household_root_path
    assert_redirected_to household_login_path
    get household_login_path
    assert_response :success
    assert_equal "noindex, nofollow", response.headers["X-Robots-Tag"]
    assert_select "meta[name='robots'][content='noindex, nofollow']"
  end

  test "a Google account that is not on the list cannot get in" do
    sign_in("stranger@example.com")
    assert_redirected_to household_login_path
    get household_root_path
    assert_redirected_to household_login_path
  end

  test "a household member sees the board" do
    sign_in("alice@example.com")
    assert_redirected_to household_root_path
    get household_root_path
    assert_response :success
    assert_select ".hh-chore-title", text: "Clean the toilet"
    assert_select ".hh-bar", 2
  end

  test "taking someone out of their household ends their session" do
    sign_in("alice@example.com")
    users(:alice).update!(home: nil)
    get household_root_path
    assert_redirected_to household_login_path
  end

  test "filters: mine and up for grabs" do
    sign_in("bob@example.com")
    get household_root_path(show: "mine")
    assert_select ".hh-chore-title", text: "Find a GP"
    assert_select ".hh-chore-title", text: "Clean the toilet", count: 0
    get household_root_path(show: "free")
    assert_select ".hh-chore-title", text: "Find a GP", count: 0
  end

  test "add, claim, complete and delete a chore" do
    sign_in("alice@example.com")
    assert_difference -> { Chore.count } do
      post household_chores_path, params: { chore: { title: "Descale the kettle", area: "Cleaning", room: "Kitchen", due_on: Date.current, repeat_unit: "month", repeat_every: 1, effort: 1 } }
    end
    chore = Chore.find_by!(title: "Descale the kettle")
    assert_equal users(:alice), chore.created_by

    post claim_household_chore_path(chore)
    assert_equal users(:alice), chore.reload.assignee

    assert_difference -> { Completion.count } do
      post complete_household_chore_path(chore)
    end
    assert_equal Date.current.next_month, chore.reload.due_on

    delete household_chore_path(chore)
    assert_not Chore.kept.exists?(chore.id)
  end

  test "a double tap on Done only counts once" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    seen = chore.completions.count
    assert_difference -> { Completion.count }, 1 do
      post complete_household_chore_path(chore), params: { seen: seen }
      post complete_household_chore_path(chore), params: { seen: seen }
    end
    assert_equal Date.current + 7, chore.reload.due_on
  end

  test "a one-off chore can only be done once" do
    sign_in("alice@example.com")
    chore = chores(:gp)
    assert_difference -> { Completion.count }, 1 do
      post complete_household_chore_path(chore), params: { seen: 0 }
      post complete_household_chore_path(chore), params: { seen: 0 }
      post complete_household_chore_path(chore)
    end
    assert chore.reload.done_at?
  end

  test "a double tap counts once even when done a full interval early" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    chore.update!(due_on: Date.current + 7, fixed_schedule: false)
    seen = chore.completions.count
    assert_difference -> { Completion.count }, 1 do
      post complete_household_chore_path(chore), params: { seen: seen }
      post complete_household_chore_path(chore), params: { seen: seen }
    end
  end

  test "Done always counts for whoever taps it: there is no button to tick it off for someone else" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    chore.update!(assignee: users(:bob))
    get household_root_path
    assert_select "button", text: /did it/, count: 0

    post complete_household_chore_path(chore), params: { seen: chore.completions.count, by: users(:bob).id }
    assert_equal users(:alice), chore.completions.order(:id).last.user
    assert_equal "Clean the toilet", Event.where(action: "chore_done").last.summary
  end

  test "the chore form offers categories to tap, and a new one can still be typed" do
    sign_in("alice@example.com")
    get new_household_chore_path
    assert_select "[data-controller='choice'] button.hh-chip[data-choice-value-param='Food']", text: "Food"
    assert_select "[data-controller='choice'] input[name='chore[area]'][required]"
  end

  test "personal chores get their own section at the top" do
    chores(:gp).update!(personal: true, assignee: users(:alice))
    sign_in("alice@example.com")
    get household_root_path
    assert_select ".hh-group--personal .hh-chore-title", text: "Find a GP"
    assert_select ".hh-group:not(.hh-group--personal) .hh-chore-title", text: "Find a GP", count: 0
    get household_root_path(show: "free")
    assert_select ".hh-group--personal", count: 0
  end

  test "the board shows today first and overdue below this week" do
    Chore.delete_all
    { "Late" => -3, "Now" => 0, "Soon" => 2, "Far" => 20 }.each do |title, days|
      homes(:ours).chores.create!(title: title, area: "Admin", due_on: Date.current + days)
    end
    sign_in("alice@example.com")
    get household_root_path
    assert_equal [ "Today", "This week", "Overdue", "Later" ], css_select(".hh-group h2").map { |h2| h2.text.strip.sub(/\s+\d+\z/, "") }
    assert_equal %w[Now Soon Late Far], css_select(".hh-chore-title").map(&:text)
  end

  test "personal chores follow the same order, so one due today comes before an overdue one" do
    Chore.delete_all
    { "Late" => -3, "Older" => -9, "Now" => 0, "Soon" => 2, "Far" => 20 }.each do |title, days|
      homes(:ours).chores.create!(title: title, area: "Admin", due_on: Date.current + days, personal: true, assignee: users(:alice))
    end
    sign_in("alice@example.com")
    get household_root_path
    assert_equal %w[Now Soon Older Late Far], css_select(".hh-group--personal .hh-chore-title").map(&:text)
  end

  test "private chores that are not for this week wait in a closed line" do
    add = ->(title, due) { Chore.create!(home: homes(:ours), title: title, area: "Admin", due_on: due, assignee: users(:alice), personal: true) }
    add["Now", Date.current]
    5.times { |i| add["Late #{i}", Date.current - 10 - i] }
    3.times { |i| add["Undated #{i}", nil] }
    add["Far", Date.current + 30]
    sign_in("alice@example.com")
    get household_root_path
    assert_select ".hh-group--personal > .hh-list .hh-chore-title", text: "Now", count: 1
    assert_select ".hh-group--personal > .hh-list .hh-chore-title", 1
    assert_select ".hh-group--personal details:not([open]) summary", /Not this week\s+9/
    assert_select ".hh-group--personal details .hh-chore-title", 9
    assert_select ".hh-group--personal h2", /Just for you, only you see these\s+1/

    Chore.where(title: "Now").delete_all
    get household_root_path
    assert_select ".hh-group--personal > .hh-list", 0
    assert_select ".hh-group--personal details .hh-chore-title", 9
  end

  test "a row leaves out what says nothing: once, quick and, under Just for you, personal" do
    Chore.delete_all
    plain = { area: "Admin", due_on: Date.current, assignee: users(:alice) }
    homes(:ours).chores.create!(title: "Plain", personal: true, **plain)
    homes(:ours).chores.create!(title: "Special", repeat_unit: "week", effort: 2, **plain)
    sign_in("alice@example.com")
    get household_root_path
    assert_equal [ "Today · Admin", "Today · Admin · Every week · Medium" ], css_select(".hh-chore-meta").map { |meta| meta.text.squish }
  end

  test "an overdue chore says since when, not how many days late, on the board and the agenda" do
    chores(:toilet).update!(due_on: Date.current - 34)
    since = "since #{(Date.current - 34).strftime("%-d\u00a0%b")}" # the date stays on one line
    sign_in("alice@example.com")
    get household_root_path
    assert_select ".hh-group--overdue h2", /Overdue/
    assert_select ".hh-group--overdue .hh-due", text: since
    assert_no_match "days late", response.body
    get household_agenda_path
    assert_select ".hh-group--overdue .hh-agenda-time", text: since
  end

  test "a chore wears its assignee's colour" do
    users(:bob).update!(color: "#3F8F5A")
    sign_in("alice@example.com")
    get household_root_path
    assert_select ".hh-chore--assigned[style*='#3F8F5A'] .hh-chore-title", text: "Find a GP"
  end

  test "I'll do it only takes a free chore: a second tap or the other person changes nothing" do
    chore = chores(:toilet)
    sign_in("alice@example.com")
    assert_difference -> { Event.where(action: "chore_claimed").count }, 1 do
      2.times { post claim_household_chore_path(chore) }
      sign_in("bob@example.com")
      post claim_household_chore_path(chore)
    end
    assert_equal users(:alice), chore.reload.assignee
    assert_equal 0, Event.where(action: "chore_released").count
  end

  test "the row offers I'll do it when free, Hand over when mine, and no text button when it is the other's" do
    free, mine, theirs = chores(:toilet), chores(:rent), chores(:gp)
    mine.update!(assignee: users(:alice))
    sign_in("alice@example.com")
    get household_root_path
    labels = [ free, mine, theirs ].map do |chore|
      row = css_select("li.hh-swipe").find { |li| li.at_css("#assign-#{chore.id}") }
      row.css(".hh-chore-actions .hh-btn--text").map { |button| button.children.reject(&:element?).map(&:text).join.strip }
    end
    assert_equal [ [ "I'll do it" ], [ "Hand over" ], [] ], labels
    assert_select "button[type=button][popovertarget=?]", "assign-#{mine.id}", text: /Hand over/, count: 1
    assert_select "#assign-#{mine.id} .hh-popover-title", text: "Who will do “Pay the rent”?"
  end

  test "the avatar menu gives a chore to the other member, who gets a push" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    get household_root_path
    assert_select "#assign-#{chore.id}[popover] button", text: /Up for grabs/

    assert_enqueued_with(job: HouseholdPushJob, args: [ [ users(:bob).id ], "Test gave you “Clean the toilet”", "", household_root_path ]) do
      post assign_household_chore_path(chore), params: { assignee_id: users(:bob).id }
    end
    assert_equal users(:bob), chore.reload.assignee
    assert_equal "chore_assigned", Event.last.action

    assert_no_enqueued_jobs(only: HouseholdPushJob) { post assign_household_chore_path(chore), params: { assignee_id: "" } }
    assert_nil chore.reload.assignee
  end

  test "taking, giving and releasing each say who has the chore now" do
    users(:bob).update!(nickname: "Bob")
    chore = chores(:toilet)
    sign_in("alice@example.com")
    post claim_household_chore_path(chore)
    assert_equal "You'll do it this time: Clean the toilet", flash[:notice]
    post assign_household_chore_path(chore), params: { assignee_id: users(:bob).id }
    assert_equal "Bob will do it: Clean the toilet", flash[:notice]
    post claim_household_chore_path(chore)
    assert_equal "Bob will do it: Clean the toilet", flash[:notice], "an old page says who has it, not that you took it"
    post assign_household_chore_path(chore), params: { assignee_id: "" }
    assert_equal "Up for grabs: Clean the toilet", flash[:notice]
    post assign_household_chore_path(chore), params: { assignee_id: users(:alice).id }
    assert_equal "You'll do it: Clean the toilet", flash[:notice], "given from the menu it stays yours"
    once = Chore.create!(home: homes(:ours), title: "Buy stamps", area: "Admin")
    post claim_household_chore_path(once)
    assert_equal "You'll do it: Buy stamps", flash[:notice]
    follow_redirect!
    assert_select ".hh-flash--notice", text: "You'll do it: Buy stamps"
    assert_select "#hh-live[role=status][data-turbo-permanent]", text: ""
  end

  test "adding a chore for someone tells them it is theirs, and the rest that it was added" do
    sign_in("alice@example.com")
    form = { title: "Buy stamps", area: "Admin", due_on: Date.current, repeat_unit: "none", repeat_every: 1, effort: 1, assignee_id: users(:bob).id }
    assert_enqueued_jobs(1, only: HouseholdPushJob) do
      assert_enqueued_with(job: HouseholdPushJob, args: [ [ users(:bob).id ], "Test gave you “Buy stamps”", "", household_root_path ]) do
        post household_chores_path, params: { chore: form }
      end
    end

    erin = homes(:ours).users.create!(email: "erin@example.com", name: "Erin")
    assert_enqueued_jobs(2, only: HouseholdPushJob) do
      assert_enqueued_with(job: HouseholdPushJob, args: [ [ erin.id ], "Test added “Buy tape”", "", household_root_path ]) do
        post household_chores_path, params: { chore: form.merge(title: "Buy tape") }
      end
    end
  end

  test "changing the owner in the edit form tells the new owner once" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    assert_enqueued_jobs(1, only: HouseholdPushJob) do
      assert_enqueued_with(job: HouseholdPushJob, args: [ [ users(:bob).id ], "Test gave you “Clean the toilet”", "", household_root_path ]) do
        patch household_chore_path(chore), params: { chore: { assignee_id: users(:bob).id } }
      end
    end
    assert_equal users(:bob), chore.reload.assignee

    assert_no_enqueued_jobs(only: HouseholdPushJob) do
      patch household_chore_path(chore), params: { chore: { assignee_id: users(:bob).id, effort: 2 } } # same owner
      patch household_chore_path(chore), params: { chore: { assignee_id: users(:alice).id } } # taken back
      patch household_chore_path(chore), params: { chore: { assignee_id: "" } } # up for grabs
      patch household_chore_path(chore), params: { chore: { assignee_id: users(:bob).id, personal: "1" } } # personal: stays with Alice
    end
    assert_equal users(:alice), chore.reload.assignee
  end

  test "a personal chore cannot be given away" do
    chore = chores(:gp)
    chore.update!(personal: true, assignee: users(:alice))
    sign_in("alice@example.com")
    get household_root_path
    assert_select "#assign-#{chore.id}", count: 0
    post assign_household_chore_path(chore), params: { assignee_id: users(:bob).id }
    assert_equal users(:alice), chore.reload.assignee
  end

  test "swiping shows Edit and Delete, and deleting a chore keeps the points already earned" do
    chore = chores(:toilet)
    chore.complete!(users(:alice))
    sign_in("alice@example.com")
    get household_root_path
    assert_select ".hh-swipe .hh-swipe-action--delete", minimum: 1
    assert_select ".hh-bar-value", text: /\A1 point/

    assert_no_difference -> { Completion.count } do
      delete household_chore_path(chore, show: "mine")
    end
    assert_redirected_to household_root_path(show: "mine")
    assert_equal "chore_deleted", Event.last.action
    get household_root_path
    assert_select ".hh-bar-value", text: /\A1 point/
  end

  test "sending the add form twice adds, logs and announces the chore once" do
    sign_in("alice@example.com")
    form = { title: "Buy stamps", area: "Admin", due_on: Date.current, repeat_unit: "none", repeat_every: 1, effort: 1, room: "", notes: "", due_time: "", assignee_id: "" }
    assert_difference -> { Chore.count } => 1, -> { Event.count } => 1 do
      assert_enqueued_jobs(1, only: HouseholdPushJob) do
        2.times do
          post household_chores_path, params: { chore: form }
          assert_redirected_to household_root_path
          assert_equal "Added: Buy stamps", flash[:notice]
        end
      end
    end

    # Another day is another task, not a double tap.
    assert_difference(-> { Chore.count }) { post household_chores_path, params: { chore: form.merge(due_on: Date.tomorrow) } }
    # So is the same one from someone else, later on, or after it was done.
    sign_in("bob@example.com")
    assert_difference(-> { Chore.count }) { post household_chores_path, params: { chore: form } }
    Chore.where(title: "Buy stamps", created_by: users(:bob)).sole.complete!(users(:bob))
    assert_difference(-> { Chore.count }) { post household_chores_path, params: { chore: form } }
    travel 3.minutes
    assert_difference(-> { Chore.count }) { post household_chores_path, params: { chore: form } }
  end

  test "adding a repeating chore again after ticking the first one off adds it" do
    sign_in("alice@example.com")
    form = { title: "Water the plants", area: "Cleaning", due_on: Date.current + 7, repeat_unit: "week", repeat_every: 1, effort: 1 }
    post household_chores_path, params: { chore: form }
    # Ticked today, so its next date is the one in the form again.
    Chore.find_by!(title: "Water the plants").complete!(users(:alice))
    assert_difference(-> { Chore.count }) { post household_chores_path, params: { chore: form } }
  end

  test "chores without a date wait in a closed Someday section, last on the board" do
    Chore.create!(home: homes(:ours), title: "Far away", area: "Admin", due_on: Date.current + 60)
    chore = Chore.create!(home: homes(:ours), title: "Sort the photos", area: "Admin")
    Chore.create!(home: homes(:ours), title: "Learn to juggle", area: "Admin", assignee: users(:alice), personal: true)
    sign_in("alice@example.com")
    get household_root_path
    last = css_select(".hh-group").last
    assert_equal [ "details", "Someday 1" ], [ last.name, last.at_css("h2").text.squish ]
    assert_nil last["open"]
    assert_equal [ "Sort the photos" ], last.css(".hh-chore-title").map(&:text)
    assert_equal "No date", last.at_css(".hh-due").text
    assert_select ".hh-group--personal .hh-chore-title", "Learn to juggle"

    get edit_household_chore_path(chore)
    assert_response :success
    get household_agenda_path
    assert_response :success
    assert_select ".hh-chore-title", text: /Sort the photos|Learn to juggle/, count: 0

    post complete_household_chore_path(chore), params: { seen: 0 }
    get household_completions_path
    assert_select ".hh-chore-title", text: "Sort the photos"
    delete household_completion_path(chore.completions.last)
    assert_nil chore.reload.done_at
  end

  test "a repeating chore or an appointment without a date is refused with a reason" do
    sign_in("alice@example.com")
    [ { repeat_unit: "week" }, { repeat_unit: "none", due_time: "10:00" } ].each do |extra|
      assert_no_difference -> { Chore.count } do
        post household_chores_path, params: { chore: { title: "x", area: "Admin", due_on: "", repeat_every: 1, effort: 1 }.merge(extra) }
      end
      assert_response :unprocessable_entity
      assert_select ".hh-errors", /is needed for a task that repeats or has a time/
    end
  end

  test "I'll do it holds for one round; the form and the menu hold for every round" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    done = -> { post complete_household_chore_path(chore), params: { seen: chore.completions.count } }
    due_again = -> { chore.reload.update!(due_on: Date.current) }

    post claim_household_chore_path(chore)
    # Saving the form with the owner unchanged is not a choice for good.
    patch household_chore_path(chore), params: { chore: { title: chore.title, assignee_id: users(:alice).id, effort: 2 } }
    assert chore.reload.taken
    done.call
    assert_nil chore.reload.assignee
    delete household_completion_path(chore.completions.last, return_to: "board")
    assert_equal users(:alice), chore.reload.assignee
    done.call
    due_again.call

    patch household_chore_path(chore), params: { chore: { assignee_id: users(:alice).id } }
    done.call
    assert_equal users(:alice), chore.reload.assignee
    due_again.call

    # Taken first, then picked in the menu: that makes it theirs for good, quietly.
    post assign_household_chore_path(chore), params: { assignee_id: "" }
    post claim_household_chore_path(chore)
    assert chore.reload.taken
    assert_no_difference -> { Event.count } do
      post assign_household_chore_path(chore), params: { assignee_id: users(:alice).id }
    end
    done.call
    assert_equal users(:alice), chore.reload.assignee
  end

  test "someone picked under Who will do it keeps a repeating chore after Done" do
    sign_in("alice@example.com")
    done = ->(chore) { post complete_household_chore_path(chore), params: { seen: chore.completions.count } }
    [ users(:alice), users(:bob) ].each do |owner|
      title = "Given to #{owner.name}"
      post household_chores_path, params: { chore: { title: title, area: "Admin", who: owner.id, due_on: Date.current, repeat_unit: "week", repeat_every: 1, effort: 1 } }
      given = Chore.find_by!(title: title)
      done.call(given)
      assert_equal [ owner, 1 ], [ given.reload.assignee, given.completions.count ]
    end

    # Taken by Alice, then given to Bob in the form.
    chore = chores(:toilet)
    post claim_household_chore_path(chore)
    patch household_chore_path(chore), params: { chore: { who: users(:bob).id } }
    done.call(chore)
    assert_equal [ users(:bob), 1 ], [ chore.reload.assignee, chore.completions.count ]
  end

  test "an edit that leaves Who will do it alone keeps a claim for one round" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    post claim_household_chore_path(chore)
    patch household_chore_path(chore), params: { chore: { title: "Clean both toilets", who: users(:alice).id } }
    post complete_household_chore_path(chore), params: { seen: 0 }
    assert_equal [ nil, 1 ], [ chore.reload.assignee, chore.completions.count ]
  end

  test "Just me is refused for a chore someone else has done, and the balance stays" do
    chore = chores(:toilet)
    chore.complete!(users(:bob))
    sign_in("alice@example.com")
    [ { who: "just_me" }, { personal: "1" } ].each do |answer| # the form, and a page from before it
      patch household_chore_path(chore), params: { chore: answer }
      assert_response :unprocessable_entity
      assert_match "Someone else has done this one, so it stays shared.", response.body
      assert_not chore.reload.personal
    end
    get household_root_path
    assert_select ".hh-bar-value", /\A1 point\b/
  end

  test "invalid input re-renders the form" do
    sign_in("alice@example.com")
    post household_chores_path, params: { chore: { title: "", area: "Cleaning", due_on: Date.current } }
    assert_response :unprocessable_entity
    assert_select ".hh-errors"
  end

  test "sign out" do
    sign_in("alice@example.com")
    delete household_logout_path
    get household_root_path
    assert_redirected_to household_login_path
  end

  test "a personal chore is only seen by its owner" do
    sign_in("alice@example.com")
    assert_no_enqueued_jobs(only: HouseholdPushJob) do
      post household_chores_path, params: { chore: { title: "Renew my passport", area: "Admin", due_on: Date.current, due_time: "10:00", personal: "1" } }
    end
    chore = Chore.find_by!(title: "Renew my passport")
    assert chore.personal
    assert_equal users(:alice), chore.assignee
    get household_root_path
    assert_select ".hh-chore-title", text: "Renew my passport"
    get household_agenda_path
    assert_select ".hh-chore-title", text: "Renew my passport"

    sign_in("bob@example.com")
    get household_root_path
    assert_select ".hh-chore-title", text: "Renew my passport", count: 0
    get household_agenda_path
    assert_select ".hh-chore-title", text: "Renew my passport", count: 0
    get edit_household_chore_path(chore)
    assert_response :not_found
    post complete_household_chore_path(chore)
    assert_response :not_found
    assert_nil chore.reload.done_at
  end

  test "finishing a personal chore tells no one and leaves the balance alone" do
    chore = chores(:gp)
    chore.update!(personal: true, assignee: users(:alice))
    sign_in("alice@example.com")
    assert_no_enqueued_jobs(only: HouseholdPushJob) { post complete_household_chore_path(chore) }
    assert chore.reload.done_at
    get household_root_path
    assert_select ".hh-bar-value", text: /\A0 points/, count: 2
  end

  test "a personal chore cannot be released to the household" do
    chore = chores(:gp)
    chore.update!(personal: true, assignee: users(:bob))
    sign_in("bob@example.com")
    post claim_household_chore_path(chore)
    assert_equal users(:bob), chore.reload.assignee
  end

  test "someone else's chore cannot be made personal" do
    chore = chores(:gp)
    sign_in("alice@example.com")
    patch household_chore_path(chore), params: { chore: { personal: "1" } }
    assert_response :unprocessable_entity
    assert_not chore.reload.personal
    assert_equal users(:bob), chore.assignee
  end

  test "a ticked repeating chore leaves the board until it is due again, and Undo brings it back" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    post complete_household_chore_path(chore), params: { seen: 0 }
    follow_redirect!
    assert_select ".hh-flash--notice", /Done/
    assert_select ".hh-flash--notice form[action=?]", household_completion_path(chore.completions.last, return_to: "board")
    assert_select ".hh-list .hh-chore-title", text: "Clean the toilet", count: 0

    delete household_completion_path(chore.completions.last, return_to: "board")
    assert_redirected_to household_root_path
    follow_redirect!
    assert_select ".hh-flash--notice", /Not done: Clean the toilet/
    assert_select ".hh-list .hh-chore-title", text: "Clean the toilet"
    assert_equal Date.current, chore.reload.due_on
  end

  test "the Done page has a Not done button and says when a chore comes back" do
    chore = chores(:toilet)
    chore.complete!(users(:alice))
    sign_in("alice@example.com")
    get household_completions_path
    assert_select ".hh-chore-actions form[action=?] button", household_completion_path(chore.completions.last), text: /Not done/
    assert_select ".hh-chore-meta", /back #{chore.reload.due_on.strftime("%a %-d %b")}/
  end

  test "Undo keeps the board filter, and a second tap says it was already taken back" do
    sign_in("alice@example.com")
    chore = chores(:toilet)
    post complete_household_chore_path(chore, show: "free"), params: { seen: 0 }
    follow_redirect!
    tick = chore.completions.last
    assert_select ".hh-flash--notice form[action=?]", household_completion_path(tick, return_to: "board", show: "free")
    delete household_completion_path(tick, return_to: "board", show: "free")
    assert_redirected_to household_root_path(show: "free")
    delete household_completion_path(tick, return_to: "board", show: "free")
    assert_redirected_to household_root_path(show: "free")
    follow_redirect!
    assert_select ".hh-flash--notice", /already taken back/
  end

  test "taking back an older tick says the chore stays done" do
    chore = chores(:toilet)
    older = chore.complete!(users(:alice))
    chore.complete!(users(:alice))
    sign_in("alice@example.com")
    delete household_completion_path(older)
    follow_redirect!
    assert_select ".hh-flash--notice", /Removed an older tick of Clean the toilet/
  end
end
