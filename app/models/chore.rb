# A household task. One-off tasks are closed when done; repeating tasks move
# their due date forward instead.
class Chore < ApplicationRecord
  # Suggestions only: area and room are free text, so each household keeps
  # its own list in the database (and nothing personal lives in this code).
  DEFAULT_AREAS = [ "Cleaning", "Laundry", "Food", "Kids", "Admin", "Family & friends", "Home & repairs" ].freeze
  REPEAT_UNITS = %w[none day weekday week month year].freeze
  EFFORTS = { 1 => "Quick", 2 => "Medium", 3 => "Big" }.freeze
  # Turns "Empty the dishwasher" into "emptied the dishwasher" for the push
  # the others get when a chore is done. Titles starting with another word fall back to quoting.
  PAST_TENSE = {
    "bring" => "brought", "buy" => "bought", "do" => "did", "feed" => "fed", "find" => "found", "get" => "got",
    "give" => "gave", "go" => "went", "hang" => "hung", "make" => "made", "mop" => "mopped", "pay" => "paid",
    "plan" => "planned", "put" => "put", "run" => "ran", "sell" => "sold", "send" => "sent", "set" => "set",
    "shop" => "shopped", "sweep" => "swept", "take" => "took", "throw" => "threw", "write" => "wrote"
  }.freeze
  REGULAR_VERBS = %w[
    apply book call cancel change check clean clear cook dust email empty fix fold iron order organise organize
    pick prepare register renew repair replace schedule sort tidy vacuum wash water
  ].freeze

  belongs_to :home
  belongs_to :assignee, class_name: "User", optional: true
  belongs_to :created_by, class_name: "User", optional: true
  has_many :completions, dependent: :destroy
  # "notes" is the chore's own text field; the thread of Note records is "remarks".
  has_many :remarks, class_name: "Note", dependent: :nullify
  # Remarks on a personal chore would otherwise become loose notes everyone sees.
  before_destroy -> { remarks.destroy_all if personal }, prepend: true

  validates :title, presence: true, length: { maximum: 200 }
  # No date means "someday". A repeating chore and an appointment can't do without.
  validates :due_on, presence: { message: "is needed for a task that repeats or has a time" }, if: -> { repeating? || due_time }
  validates :area, presence: true, length: { maximum: 40 }
  validates :room, length: { maximum: 40 }
  validates :repeat_unit, inclusion: { in: REPEAT_UNITS }
  validates :repeat_every, numericality: { only_integer: true, in: 1..365 }
  validates :effort, inclusion: { in: EFFORTS.keys }
  validates :assignee, presence: true, unless: -> { assignee_id.nil? }
  validate :assignee_lives_here
  # A personal chore belongs to one person and only they see it.
  validates :assignee, presence: { message: "is needed for a personal task" }, if: :personal
  validate :stays_shared_with_others_work, if: -> { persisted? && personal && personal_changed? && assignee_id }
  # Optional time of day ("14:30") for appointments; without it a chore is all-day.
  validates :due_time, format: { with: /\A([01]\d|2[0-3]):[0-5]\d\z/ }, allow_nil: true

  # A weekday chore never falls on a weekend, also not the first time.
  before_validation -> { self.due_on = due_on.next_day while due_on.on_weekend? }, if: -> { repeat_unit == "weekday" && due_on }

  # "taken" means the owner tapped "I'll do it": theirs for this round only.
  # An owner set any other way (form, menu, API) stays, whoever sets it.
  before_save -> { self.taken = false if personal || assignee_id.nil? || (assignee_id_changed? && !taken_changed?) }

  normalizes :due_time, with: ->(value) { (match = value.strip.match(/\A(\d{1,2}):(\d{2})(:\d{2})?\z/)) ? format("%02d:%s", match[1].to_i, match[2]) : value.strip.presence }

  # Timed chores are appointments and get an event in the shared Google Calendar.
  CALENDAR_FIELDS = %w[title notes area room due_on due_time assignee_id personal deleted_at].freeze
  after_commit :sync_calendar, on: %i[create update], if: -> { home.assistant? && (due_time || due_time_before_last_save) && saved_changes.keys.intersect?(CALENDAR_FIELDS) }
  # A second after_commit naming the same method would replace the first.
  after_destroy_commit -> { HouseholdCalendarJob.perform_later(id) }, if: -> { home.assistant? && due_time }

  # Deleted with ticks on it: hidden everywhere, but its ticks still count (see remove!).
  scope :kept, -> { where(deleted_at: nil) }
  scope :pending, -> { kept.where(done_at: nil) }
  scope :dated, -> { where.not(due_on: nil) }
  scope :finished, -> { where.not(done_at: nil) }
  scope :shared, -> { where(personal: false) }
  # Everything a member may see: only their own home, and within it the shared
  # chores and their own personal ones. Screens start from this scope. For
  # ticks use Completion.visible_to, which keeps those of deleted chores.
  scope :visible_to, ->(user) { with_deleted_visible_to(user).kept }
  scope :with_deleted_visible_to, ->(user) { where(home_id: user.home_id, personal: false).or(where(home_id: user.home_id, assignee: user)) }

  def self.area_options
    (DEFAULT_AREAS + distinct.pluck(:area)).uniq.sort
  end

  def self.room_options
    where.not(room: [ nil, "" ]).distinct.order(:room).pluck(:room)
  end

  # Who else hears about this chore: nobody when it is personal.
  def audience(except:)
    personal ? User.none : home.users.where.not(id: except)
  end

  def repeating?
    repeat_unit != "none"
  end

  # A repeating chore that was ticked off stays off the board until it is due
  # again, like a finished one-off. Editing it (a new date, say) brings it back.
  def resting?(today = Date.current)
    return false unless repeating? && !deleted_at? && due_on > today

    last = completions.max_by(&:created_at)
    last.present? && last.created_at >= updated_at - 1.second
  end

  # Returns the new tick, so the board's Undo takes back exactly this one. The
  # next round of a chore someone had taken is up for grabs again.
  def complete!(user, on: Date.current)
    transaction do
      taken_by = assignee if repeating? && taken && !personal
      completion = completions.create!(user: user, completed_on: on, effort: effort, planning: planning, previous_due_on: due_on, taken_by: taken_by)
      self.assignee = nil if taken_by
      repeating? ? update!(due_on: next_due_after(on)) : update!(done_at: Time.current)
      completion
    end
  end

  # Deletes the chore. A shared one that was ticked before is only hidden, so
  # the work done on it stays in the balance and on the Done page. It is also
  # marked done: code from before deleted_at then keeps it off the board too.
  # Skips validations: an old chore that no longer passes them can still go.
  def remove!
    with_lock do
      next destroy! if personal || completions.none?
      next if deleted_at?

      remarks.update_all(chore_id: nil) # loose notes from here on, as after a real delete
      now = Time.current
      self.deleted_at = now
      self.done_at ||= now
      save!(validate: false)
    end
  end

  # Takes a tick back. Only the latest one puts the chore back as it was
  # (also over a date edited by hand since); an older one just leaves the
  # history. Ticks from before previous_due_on existed fall back to the day done.
  # Whoever had taken it has it again, unless someone else took the chore or got
  # it in the meantime. A deleted chore stays deleted. Returns whether the chore
  # came back.
  def undo!(completion)
    transaction do
      latest = !deleted_at? && completion == completions.order(:created_at, :id).last
      if latest
        taken_by = completion.taken_by
        assign_attributes(assignee: taken_by, taken: true) if taken_by && taken_by.home_id == home_id && assignee_id.nil? && !personal
        update!(done_at: nil, due_on: completion.previous_due_on || (repeating? ? completion.completed_on : due_on))
      end
      completion.destroy!
      latest
    end
  end

  # Fixed schedules keep their calendar rhythm (rent on the 25th), and so do
  # weekdays, whatever the box says. The others restart from the day the chore
  # was done (clean the shower a week later).
  # A round that falls on the day of a late tick stays on the board: the tick
  # was for the earlier one.
  def next_due_after(on)
    return advance(on) unless fixed_schedule || repeat_unit == "weekday"

    date = advance(due_on)
    date = advance(date) while date < on
    date
  end

  # The days in range this chore falls on: its due date, then (for repeating
  # chores) the dates after it. Those later dates are a forecast: unless the
  # schedule is fixed, they move when the chore is done early or late.
  def occurrences(range)
    dates = []
    date = due_on
    while date <= range.end
      dates << date if range.cover?(date)
      next_date = advance(date)
      break if next_date <= date # one-off chores, and a guard against bad data

      date = next_date
    end
    dates
  end

  # Whether a round falls on this day, also when an earlier one was missed: that
  # must not hide today's. Only where the rounds are days on the calendar (daily,
  # weekdays, a fixed schedule); the others stay overdue until they are done.
  # The board, the agenda and the morning reminder all follow this.
  def due_today?(today = Date.current)
    return false if due_on.nil? || due_on > today

    due_on == today || ((fixed_schedule || repeat_unit.in?(%w[day weekday])) && occurrences(today..today).any?)
  end

  def bucket(today = Date.current)
    if due_on.nil? then :someday
    elsif due_today?(today) then :today
    elsif due_on < today then :overdue
    elsif due_on <= today + 6 then :week
    else :later
    end
  end

  # An old one-off that can go to Someday in one tap. A repeating chore and an
  # appointment need their date.
  def postponable?(today = Date.current)
    due_on.present? && due_on < today && !repeating? && due_time.nil? && !done_at? && !deleted_at?
  end

  def done_sentence(name)
    verb, rest = title.strip.split(/\s+/, 2)
    past = PAST_TENSE[verb.downcase] || (regular_past(verb.downcase) if REGULAR_VERBS.include?(verb.downcase))
    past ? [ name, past, rest ].compact.join(" ") : "#{name} finished “#{title.strip}”"
  end

  def repeat_label
    return "Once" unless repeating?

    repeat_every == 1 ? "Every #{repeat_unit}" : "Every #{repeat_every} #{repeat_unit.pluralize}"
  end

  def effort_label
    EFFORTS.fetch(effort, effort.to_s)
  end

  def last_done_on
    completions.maximum(:completed_on)
  end

  def as_api_json
    {
      id: id, title: title, notes: notes, area: area, room: room, due_on: due_on, due_time: due_time,
      repeat_unit: repeat_unit, repeat_every: repeat_every, fixed_schedule: fixed_schedule,
      effort: effort, planning: planning, personal: personal, assignee_email: assignee&.email,
      done_at: done_at, last_done_on: last_done_on, updated_at: updated_at
    }
  end

  private

  def assignee_lives_here
    errors.add(:assignee, "is not in this household") if assignee && assignee.home_id != home_id
  end

  # A personal chore's ticks count for no one and go when it is deleted, so
  # what someone else did on it would disappear.
  def stays_shared_with_others_work
    return if completions.where.not(user_id: assignee_id).or(completions.where(user_id: nil)).none?

    errors.add(:personal, "Someone else has done this one, so it stays shared. Add a new private task instead.")
  end

  def sync_calendar
    HouseholdCalendarJob.perform_later(id)
  end

  def regular_past(verb)
    if verb.end_with?("e") then "#{verb}d"
    elsif verb.match?(/[^aeiou]y\z/) then "#{verb.delete_suffix("y")}ied"
    else "#{verb}ed"
    end
  end

  def advance(date)
    case repeat_unit
    when "day" then date.advance(days: repeat_every)
    # Monday to Friday only, e.g. daycare drop-off: Friday moves on to Monday.
    when "weekday" then repeat_every.times.reduce(date) { |day, _| day = day.next_day; day = day.next_day while day.on_weekend?; day }
    when "week" then date.advance(weeks: repeat_every)
    when "month" then date.advance(months: repeat_every)
    when "year" then date.advance(years: repeat_every)
    else date
    end
  end
end
