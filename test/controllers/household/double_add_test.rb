require "test_helper"
require_relative "../../support/database_lock_helper"

# Two Add requests at the same moment, each on its own database connection.
# That needs committed rows, so this class runs without the usual transaction
# and cleans up after itself.
class Household::DoubleAddTest < ActionDispatch::IntegrationTest
  include DatabaseLockHelper
  self.use_transactional_tests = false

  TITLE = "Added twice at once"

  setup do
    @old = ENV["HOUSEHOLD_EMAILS"]
    ENV["HOUSEHOLD_EMAILS"] = "alice@example.com,bob@example.com"
    OmniAuth.config.test_mode = true
    OmniAuth.config.mock_auth[:google_oauth2] = OmniAuth::AuthHash.new(provider: "google_oauth2", uid: "alice", info: { email: "alice@example.com", first_name: "Test" })
  end

  teardown do
    Event.where(summary: TITLE).delete_all
    Chore.where(title: TITLE).destroy_all
    ENV["HOUSEHOLD_EMAILS"] = @old
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  test "two Add requests at the same moment add one chore" do
    send_twice
    assert_equal 1, Chore.where(title: TITLE).count
    assert_equal 1, Event.where(summary: TITLE).count
  end

  test "two Add as done requests at the same moment add and tick one chore" do
    send_twice(done: "1")
    assert_equal 1, Chore.where(title: TITLE).sole.completions.count
    assert_equal 2, Event.where(summary: TITLE).count
  end

  private

  def send_twice(**extra)
    phones = Array.new(2) { open_session.tap { |phone| phone.get "/auth/google_oauth2/callback" } }
    form = { title: TITLE, area: "Admin", due_on: Date.current, repeat_unit: "none", repeat_every: 1, effort: 1 }

    # While this holds the home's row, both requests get as far as they can.
    requests = homes(:ours).with_lock do
      threads = phones.map { |phone| Thread.new { phone.post household_chores_path, params: { chore: form, **extra } } }
      wait_for_blocked_connections(2)
      threads
    end

    assert_equal [ 303, 303 ], requests.map(&:value)
  end
end
