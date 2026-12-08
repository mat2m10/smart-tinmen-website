namespace :counter do
  desc "Print the aggregate counter (ST-16) for the last 30 days (DAYS=n to change)"
  task report: :environment do
    days = ENV.fetch("DAYS", "30").to_i.clamp(1, 366)
    table = DailyCount.report(days: days)
    keys = DailyCount::KEYS
    widths = keys.map { |k| [ k.length, 5 ].max }

    puts ([ "day".ljust(10) ] + keys.zip(widths).map { |k, w| k.rjust(w) }).join("  ")
    table.each do |day, counts|
      puts ([ day.iso8601 ] + keys.zip(widths).map { |k, w| counts[k].to_s.rjust(w) }).join("  ")
    end
    totals = keys.map { |k| table.values.sum { |c| c[k] } }
    puts ([ "total".ljust(10) ] + totals.zip(widths).map { |t, w| t.to_s.rjust(w) }).join("  ")
  end
end
