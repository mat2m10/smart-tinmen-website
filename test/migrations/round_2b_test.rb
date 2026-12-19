require "test_helper"
require Rails.root.join("db/migrate/20261219210000_add_morning_reminder_to_users").to_s
require Rails.root.join("db/migrate/20261219210100_add_taken_to_chores").to_s

# Runs the migrations down and up again with rows that use the new columns.
# Everything, the schema changes too, is rolled back after the test.
class Round2bTest < ActiveSupport::TestCase
  MIGRATIONS = [ AddMorningReminderToUsers, AddTakenToChores ].freeze

  def after_teardown
    super
    reset_schema_caches
  end

  test "down and up keep every row, and start again with the defaults" do
    users(:alice).update!(morning_reminder: true)
    chore = chores(:toilet)
    chore.update!(assignee: users(:alice), taken: true)
    tick = chore.complete!(users(:alice))
    chore.update!(assignee: users(:alice), taken: true)

    migrate(:down)
    assert_not connection.column_exists?(:users, :morning_reminder)
    assert_not connection.column_exists?(:chores, :taken)
    assert_not connection.column_exists?(:completions, :taken_by_id)
    assert_equal users(:alice).id, Chore.find(chore.id).assignee_id
    assert Completion.exists?(tick.id)

    migrate(:up)
    assert_equal [ false, nil ], User.where(id: users(:alice)).pick(:morning_reminder, :last_reminded_on)
    assert_equal false, Chore.where(id: chore.id).pick(:taken)
    assert_nil Completion.find(tick.id).taken_by_id
  end

  private

  def connection = ActiveRecord::Base.connection

  def migrate(direction)
    ordered = direction == :down ? MIGRATIONS.reverse : MIGRATIONS
    ActiveRecord::Migration.suppress_messages { ordered.each { |migration| migration.new.migrate(direction) } }
    reset_schema_caches
  end

  def reset_schema_caches
    connection.clear_cache!
    connection.schema_cache.clear!
    [ User, Chore, Completion ].each(&:reset_column_information)
  end
end
