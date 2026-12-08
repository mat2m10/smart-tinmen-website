# Cookie-free aggregate counter (ST-16): one row per day and key, holding only
# how many times that thing happened. No visitor data of any kind.
class CreateDailyCounts < ActiveRecord::Migration[8.1]
  def change
    create_table :daily_counts do |t|
      t.date :day, null: false
      t.string :key, null: false
      t.integer :count, null: false, default: 0
    end
    add_index :daily_counts, %i[day key], unique: true
  end
end
