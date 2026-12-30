# Looks every minute whether the morning reminder is due. It is one
# low-priority thread in the web process, started from config/puma.rb. Errors
# are logged and the next minute tries again: it never takes the site down.
class Household::ReminderClock
  INTERVAL = 60

  def self.start
    return unless Household::MorningReminder.enabled?

    Rails.logger.info("Reminder clock started")
    Thread.new do
      Thread.current.name = "household-reminders"
      Thread.current.priority = -1
      loop do
        tick
        sleep INTERVAL
      end
    end
  end

  def self.tick
    Rails.application.executor.wrap do
      sent = Household::MorningReminder.run
      Rails.logger.info("Morning reminder sent to #{sent}") if sent.positive?
    end
  rescue StandardError => e
    Rails.logger.error("Morning reminder failed: #{e.class}")
  end
end
