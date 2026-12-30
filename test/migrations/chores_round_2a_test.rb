require "test_helper"
require Rails.root.join("db/migrate/20261219120000_allow_chores_without_a_date").to_s
require Rails.root.join("db/migrate/20261219120100_add_deleted_at_to_chores").to_s

# Runs each migration down and up again with rows that depend on it.
# Everything, the schema changes too, is rolled back after the test.
class ChoresRound2aTest < ActiveSupport::TestCase
  def after_teardown
    super
    reset_schema_caches
  end

  test "undated chores get the day they were added on the way down, dated ones keep theirs" do
    # 23:30 UTC is already the next day in Amsterdam.
    undated = Chore.create!(home: homes(:ours), title: "Someday", area: "Admin", created_at: Time.utc(2026, 11, 3, 23, 30))
    before = chores(:gp).due_on

    migrate(AllowChoresWithoutADate, :down)
    assert_equal false, column("due_on").null
    assert_equal Date.new(2026, 11, 4), Chore.find(undated.id).due_on
    assert_equal before, Chore.find(chores(:gp).id).due_on

    migrate(AllowChoresWithoutADate, :up)
    assert_equal true, column("due_on").null
    assert Chore.find(undated.id).update(due_on: nil)
  end

  test "a hidden chore stays off the board, with its ticks, on the way down and up" do
    chore = chores(:toilet)
    chore.complete!(users(:alice))
    chore.remove!

    migrate(AddDeletedAtToChores, :down)
    assert_nil column("deleted_at")
    assert Chore.find(chore.id).done_at
    assert_equal 1, Completion.where(chore_id: chore.id).count

    migrate(AddDeletedAtToChores, :up)
    assert column("deleted_at")
    assert_not_includes Chore.pending, Chore.find(chore.id)
    assert_includes Chore.kept, chores(:gp)
  end

  private

  def connection = ActiveRecord::Base.connection

  def column(name) = connection.columns(:chores).find { |column| column.name == name }

  def migrate(migration, direction)
    ActiveRecord::Migration.suppress_messages { migration.new.migrate(direction) }
    reset_schema_caches
  end

  def reset_schema_caches
    connection.clear_cache!
    connection.schema_cache.clear!
    Chore.reset_column_information
  end
end
