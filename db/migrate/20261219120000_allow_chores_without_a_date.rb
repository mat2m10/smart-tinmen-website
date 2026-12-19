# A chore can be for "someday". Existing dates stay: nobody can tell from the
# data which of them were real.
class AllowChoresWithoutADate < ActiveRecord::Migration[8.1]
  def up
    change_column_null :chores, :due_on, true
  end

  # The code from before this migration can't show a chore without a date. Run
  # this before going back to it: undated chores get the day they were added.
  def down
    execute <<~SQL
      UPDATE chores
      SET due_on = (created_at AT TIME ZONE 'UTC' AT TIME ZONE 'Europe/Amsterdam')::date
      WHERE due_on IS NULL
    SQL
    change_column_null :chores, :due_on, false
  end
end
