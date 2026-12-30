# A shared chore that was ticked before is hidden when it is deleted, so its
# ticks keep counting. Chore#remove! also sets done_at, so without this column
# such a chore still stays off the board, as a finished one.
class AddDeletedAtToChores < ActiveRecord::Migration[8.1]
  def change
    add_column :chores, :deleted_at, :datetime
  end
end
