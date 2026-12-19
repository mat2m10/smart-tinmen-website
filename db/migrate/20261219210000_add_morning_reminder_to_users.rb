# The morning reminder is off until a member turns it on. last_reminded_on is
# what keeps two processes from reminding the same person twice on one day.
class AddMorningReminderToUsers < ActiveRecord::Migration[8.1]
  def change
    add_column :users, :morning_reminder, :boolean, default: false, null: false
    add_column :users, :last_reminded_on, :date
  end
end
