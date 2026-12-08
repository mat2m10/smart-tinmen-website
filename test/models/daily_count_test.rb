require "test_helper"

class DailyCountTest < ActiveSupport::TestCase
  test "bump creates the row once and then increments it" do
    3.times { DailyCount.bump("page_view") }
    DailyCount.bump("page_view", day: Date.yesterday)
    assert_equal 3, DailyCount.find_by(day: Date.current, key: "page_view").count
    assert_equal 1, DailyCount.find_by(day: Date.yesterday, key: "page_view").count
    assert_equal 2, DailyCount.count
  end

  test "bump refuses keys outside the allowlist" do
    assert_raises(ArgumentError) { DailyCount.bump("visitor:42") }
  end

  test "the table holds only a day, a key and a number" do
    assert_equal %w[count day id key], DailyCount.column_names.sort
  end

  test "report fills every day and key, zeros included" do
    DailyCount.bump("mail_link_click", day: Date.new(2027, 1, 14))
    table = DailyCount.report(days: 3, today: Date.new(2027, 1, 15))
    assert_equal [ Date.new(2027, 1, 13), Date.new(2027, 1, 14), Date.new(2027, 1, 15) ], table.keys
    assert_equal 1, table[Date.new(2027, 1, 14)]["mail_link_click"]
    assert_equal 0, table[Date.new(2027, 1, 15)]["page_view"]
    assert_equal DailyCount::KEYS, table[Date.new(2027, 1, 13)].keys
  end
end
