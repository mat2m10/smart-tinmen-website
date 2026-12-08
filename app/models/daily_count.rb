# How many times something happened on the public site per day (ST-16).
# Only the date, a fixed key and a number are stored: no IP address, user
# agent, visitor id, cookie or referrer.
class DailyCount < ApplicationRecord
  # Counted by the server on each human page view of the home page.
  SERVER_KEYS = %w[
    page_view
    linkedin_referral
  ].freeze

  # Sent by the browser to POST /count.
  CLIENT_KEYS = %w[
    start_project_click
    mail_link_click
    copy_address_click
    field_lab_sow
  ].freeze

  KEYS = (SERVER_KEYS + CLIENT_KEYS).freeze

  validates :key, inclusion: { in: KEYS }

  # Adds one to today's count for key in a single atomic statement.
  def self.bump(key, day: Date.current)
    raise ArgumentError, "unknown counter key: #{key.inspect}" unless KEYS.include?(key)

    upsert({ day: day, key: key, count: 1 },
           unique_by: %i[day key],
           on_duplicate: Arel.sql("count = daily_counts.count + 1"),
           record_timestamps: false)
  end

  # { Date => { key => count } } for the last `days` days, today included.
  def self.report(days: 30, today: Date.current)
    range = (today - (days - 1))..today
    counts = where(day: range).pluck(:day, :key, :count)
    range.index_with { |day| KEYS.index_with { 0 } }.tap do |table|
      counts.each { |day, key, count| table[day][key] = count if table[day].key?(key) }
    end
  end
end
