# "I'll do it" on a repeating chore counts for one round. Owners there today
# stay as they are: nothing says which of them were only taken for a round.
class AddTakenToChores < ActiveRecord::Migration[8.1]
  def change
    add_column :chores, :taken, :boolean, default: false, null: false
    add_reference :completions, :taken_by, foreign_key: { to_table: :users, on_delete: :nullify }
  end
end
