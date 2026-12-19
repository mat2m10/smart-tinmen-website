require "test_helper"

# Deleting a shared chore that was ticked before hides it and keeps its ticks.
class Household::DeletedChoresTest < ActionDispatch::IntegrationTest
  include ActiveJob::TestHelper

  TOKEN = "t" * 40
  ENV_KEYS = %w[HOUSEHOLD_EMAILS HOUSEHOLD_API_TOKEN HOUSEHOLD_CALENDAR_TOKEN].freeze

  setup do
    @old = ENV.to_h.slice(*ENV_KEYS)
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com,bob@example.com"
    ENV["HOUSEHOLD_API_TOKEN"] = ENV["HOUSEHOLD_CALENDAR_TOKEN"] = TOKEN
    OmniAuth.config.test_mode = true
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice", info: { email: "alice@example.com", first_name: "Test" })
    get "/auth/google_oauth2/callback"

    @chore = homes(:ours).chores.create!(title: "Polish the silver", area: "Silverware", room: "Pantry", due_on: Date.current, repeat_unit: "day", effort: 2)
    @ticks = [ users(:alice), users(:bob), users(:bob) ].map { |user| @chore.complete!(user) }
    @chore.update!(due_on: Date.current, assignee: users(:alice))
  end

  teardown do
    ENV_KEYS.each { |key| ENV[key] = @old[key] }
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  def api = { "Authorization" => "Bearer #{TOKEN}" }

  def balance
    get household_root_path
    css_select(".hh-bar-value").map { |bar| bar.text.squish }
  end

  test "it is gone from every list of chores, and the balance stays as it was" do
    before = balance
    badge = users(:alice).badge_count
    delete household_chore_path(@chore)
    assert_equal [ "4 points · 0 planning", "2 points · 0 planning" ], before
    assert_equal before, balance
    assert_equal badge - 1, users(:alice).badge_count

    [ household_root_path, household_agenda_path ].each do |path|
      get path
      assert_select ".hh-chore-title", text: "Polish the silver", count: 0
    end
    get household_calendar_path(key: TOKEN)
    assert_not_includes response.body, "Polish the silver"
    [ nil, "true" ].each do |include_done|
      get household_api_chores_path(include_done: include_done), headers: api
      assert_not_includes response.body, "Polish the silver"
    end
    get new_household_chore_path
    assert_no_match(/Silverware|Pantry/, response.body)
  end

  test "its ticks stay on the Done page, under Recently done and in the API" do
    delete household_chore_path(@chore)
    get household_root_path
    assert_select ".hh-done li", text: /Polish the silver/, count: 3
    get household_completions_path
    assert_select ".hh-chore-title", text: "Polish the silver", count: 3
    assert_no_match(/· back /, response.body)
    get household_api_completions_path, headers: api
    assert_equal 3, response.parsed_body.count { |tick| tick["title"] == "Polish the silver" }
  end

  test "taking back a tick removes only the tick, also the latest one" do
    delete household_chore_path(@chore)
    delete household_completion_path(@ticks.last)
    assert_equal "Removed the tick of Polish the silver; its points are off the counter", flash[:notice]
    assert_not Completion.exists?(@ticks.last.id)
    assert @chore.reload.deleted_at
    assert @chore.done_at
    patch household_completion_path(@ticks.first), params: { completion: { user_id: users(:bob).id } }
    assert_equal users(:bob), @ticks.first.reload.user
  end

  test "an old page can't open, change, tick, take, give, delete or annotate it" do
    delete household_chore_path(@chore)
    before = @chore.reload.attributes
    get edit_household_chore_path(@chore)
    assert_response :not_found
    patch household_chore_path(@chore), params: { chore: { title: "Back" } }
    assert_response :not_found
    post complete_household_chore_path(@chore), params: { seen: 3 }
    assert_response :not_found
    post claim_household_chore_path(@chore)
    assert_response :not_found
    post assign_household_chore_path(@chore), params: { assignee_id: users(:bob).id }
    assert_response :not_found
    delete household_chore_path(@chore)
    assert_response :not_found
    post household_notes_path, params: { note: { body: "Hi", chore_id: @chore.id } }
    assert_response :not_found

    patch household_api_chore_path(@chore), params: { chore: { title: "Back" } }, headers: api
    assert_response :not_found
    post complete_household_api_chore_path(@chore), params: { completion: { by: "alice@example.com" } }, headers: api
    assert_response :not_found
    post household_api_notes_path, params: { note: { body: "Hi", chore_id: @chore.id } }, headers: api
    assert_response :unprocessable_entity
    assert_equal before, @chore.reload.attributes
    assert_equal 3, @chore.completions.count
  end

  test "notes on it become loose notes, as with any deleted chore" do
    note = Note.create!(user: users(:bob), chore: @chore, body: "Use the soft cloth")
    delete household_chore_path(@chore)
    assert_nil note.reload.chore_id
    get household_notes_path
    assert_select ".hh-note-body", /Use the soft cloth/
  end

  test "chores never done and personal chores are really deleted" do
    delete household_chore_path(chores(:toilet))
    assert_not Chore.exists?(chores(:toilet).id)

    mine = homes(:ours).chores.create!(title: "Secret", area: "Admin", due_on: Date.current, repeat_unit: "day", assignee: users(:alice), personal: true)
    tick = mine.complete!(users(:alice))
    delete household_chore_path(mine)
    assert_not Chore.exists?(mine.id)
    assert_not Completion.exists?(tick.id)
  end

  test "another home never sees the ticks" do
    delete household_chore_path(@chore)
    carol = Home.create!(name: "Next door").users.create!(email: "carol@example.com")
    assert_empty Completion.visible_to(carol)
    assert_equal 3, Completion.visible_to(users(:bob)).count
  end

  test "its calendar event is removed" do
    @chore.update!(due_time: "09:00")
    assert_enqueued_with(job: HouseholdCalendarJob, args: [ @chore.id ]) { delete household_chore_path(@chore) }

    chores(:gp).update!(due_time: "10:00")
    calls = []
    calendar = Object.new
    calendar.define_singleton_method(:upsert) { |chore| calls << [ :upsert, chore.id ] }
    calendar.define_singleton_method(:delete) { |id| calls << [ :delete, id ] }
    original = Household::GoogleCalendar.method(:from_env)
    Household::GoogleCalendar.define_singleton_method(:from_env) { calendar }
    begin
      HouseholdCalendarJob.perform_now(@chore.id)
      HouseholdCalendarJob.perform_now(chores(:gp).id)
    ensure
      Household::GoogleCalendar.define_singleton_method(:from_env, original)
    end
    assert_equal [ [ :delete, @chore.id ], [ :upsert, chores(:gp).id ] ], calls
  end

  test "a chore that no longer passes validation can still be deleted" do
    @chore.update_columns(area: "")
    delete household_chore_path(@chore)
    assert @chore.reload.deleted_at
  end
end
