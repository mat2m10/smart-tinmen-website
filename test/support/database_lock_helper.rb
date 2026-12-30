# For tests that let two database connections run into the same lock. They
# need committed rows: set use_transactional_tests to false and clean up.
module DatabaseLockHelper
  private

  def wait_for_blocked_connections(count)
    deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + 10
    until blocked_connections == count
      flunk "expected #{count} connections waiting for the lock" if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
      sleep 0.02
    end
  end

  # Inside a transaction Postgres keeps showing the first snapshot of its
  # activity view, so drop that before each look.
  def blocked_connections
    ActiveRecord::Base.connection.execute("SELECT pg_stat_clear_snapshot()")
    ActiveRecord::Base.connection.select_value("SELECT COUNT(*) FROM pg_stat_activity WHERE datname = current_database() AND wait_event_type = 'Lock'")
  end
end
