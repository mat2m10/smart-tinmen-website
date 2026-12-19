require "test_helper"

# Two Add requests at the same moment, each on its own database connection.
# That needs committed rows, so this class runs without the usual transaction
# and cleans up after itself.
class Household::DoubleAddTest < ActionDispatch::IntegrationTest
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
    Chore.where(title: TITLE).delete_all
    ENV["HOUSEHOLD_EMAILS"] = @old
    OmniAuth.config.mock_auth[:google_oauth2] = nil
    OmniAuth.config.test_mode = false
  end

  test "two Add requests at the same moment add one chore" do
    phones = Array.new(2) { open_session.tap { |phone| phone.get "/auth/google_oauth2/callback" } }
    form = { title: TITLE, area: "Admin", due_on: Date.current, repeat_unit: "none", repeat_every: 1, effort: 1 }

    # While this holds the home's row, both requests get as far as they can.
    requests = homes(:ours).with_lock do
      threads = phones.map { |phone| Thread.new { phone.post household_chores_path, params: { chore: form } } }
      wait_until { waiting_for_a_lock == 2 }
      threads
    end

    assert_equal [ 303, 303 ], requests.map(&:value)
    assert_equal 1, Chore.where(title: TITLE).count
    assert_equal 1, Event.where(summary: TITLE).count
  end

  private

  # Inside a transaction Postgres keeps showing the first snapshot of its
  # activity view, so drop that before each look.
  def waiting_for_a_lock
    Chore.connection.execute("SELECT pg_stat_clear_snapshot()")
    Chore.connection.select_value("SELECT COUNT(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")
  end

  def wait_until
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 10
    until yield
      flunk "the two requests never met at the lock" if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.02
    end
  end
end
