# One push in the morning to each member who asked for it, with the chores due
# that day that are theirs or up for grabs (see Chore#due_today?). Overdue
# chores and chores without a date are left out, and with nothing due there is
# no push.
class Household::MorningReminder
  # Amsterdam time. At 8, with room to catch up after a restart, but never
  # later in the day.
  HOURS = (8...11)
  MAX_TITLES = 4
  # How long the message waits for a phone that is off.
  TTL = 3.hours

  # HOUSEHOLD_REMINDERS=off in the environment stops all reminders.
  def self.enabled?
    !ENV["HOUSEHOLD_REMINDERS"].to_s.strip.downcase.in?(%w[off false no 0])
  end

  # Whoever turns it on from here on starts tomorrow.
  def self.started_today?
    Time.current.hour >= HOURS.begin
  end

  # Safe to call as often as you like, from several processes at once. Returns
  # how many people were sent a reminder.
  def self.run
    return 0 unless enabled? && HOURS.cover?(Time.current.hour)

    today = Date.current
    waiting(today).ids.count { |id| claim(id, today) && remind(User.find(id), today) }
  end

  def self.waiting(today)
    User.where(morning_reminder: true, id: PushSubscription.select(:user_id)).where.not(home_id: nil)
        .merge(User.where(last_reminded_on: nil).or(User.where(last_reminded_on: ...today)))
  end

  # Takes the day for this person in one statement: of two processes only one
  # changes the row. It comes before sending, so a crash in between costs a
  # reminder but can never send a second one.
  def self.claim(id, today)
    waiting(today).where(id: id).update_all(last_reminded_on: today) == 1
  end

  def self.remind(user, today)
    chores = Chore.visible_to(user).pending.where(due_on: ..today, assignee_id: [ user.id, nil ]).select { |chore| chore.due_today?(today) }
    return false if chores.empty?

    chores.sort_by! { |chore| [ chore.due_time || "24", chore.title ] }
    lines = chores.first(MAX_TITLES).map { |chore| line(chore) }
    lines << "and #{chores.size - MAX_TITLES} more" if chores.size > MAX_TITLES
    PushSubscription.notify(User.where(id: user), title: "Today: #{chores.size} #{"chore".pluralize(chores.size)}", body: lines.join("\n"), ttl: TTL).positive?
  end

  def self.line(chore)
    [ chore.due_time, chore.title.truncate(45), ("(up for grabs)" unless chore.assignee_id) ].compact.join(" ")
  end

  private_class_method :waiting, :claim, :remind, :line
end
