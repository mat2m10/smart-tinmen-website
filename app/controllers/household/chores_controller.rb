class Household::ChoresController < Household::BaseController
  # The sections of the board, top to bottom: today first, old chores below this week.
  BUCKETS = { today: "Today", week: "This week", overdue: "Overdue", later: "Later", someday: "Someday" }.freeze

  FORM_FIELDS = %i[title notes area room due_on due_time repeat_unit repeat_every fixed_schedule effort planning assignee_id personal].freeze
  DOUBLE_TAP = 2.minutes

  before_action :set_chore, only: %i[edit update destroy complete claim assign someday undo_someday]

  def index
    @filter = params[:show].presence_in(%w[mine free]) || "all"
    chores = Chore.visible_to(current_user).pending.includes(:assignee, :completions, :remarks).order(:due_on, :title)
    chores = chores.where(assignee: current_user) if @filter == "mine"
    chores = chores.where(assignee_id: nil) if @filter == "free"
    # Your personal chores get their own section at the top, in the same order as
    # the board. What is not for this week folds away, so today stays near the top.
    personal, shared = chores.reject(&:resting?).partition(&:personal)
    @personal, @personal_rest = personal.group_by(&:bucket).values_at(*BUCKETS.keys).compact.flatten.partition { |chore| chore.bucket.in?(%i[today week]) }
    @buckets = shared.group_by(&:bucket)

    # The balance compares shared work only; personal chores count for no one.
    # Work on a chore that was deleted later still counts.
    recent = Completion.where(completed_on: 30.days.ago.to_date.., chore: current_user.home.chores.shared)
    @users = current_user.home.users.order(:name, :email)
    @effort = recent.group(:user_id).sum(:effort)
    @planning = recent.where(planning: true).group(:user_id).count
    @note = Note.new
  end

  def new
    @chore = Chore.new(area: params[:area].presence || "Home & repairs")
  end

  # "Add as done" (params[:done]) is for work you already did: the chore is added
  # and ticked for you in one go, and the others only get the "done" message.
  # A double tap on either button sends the form twice. The second one, also when
  # both arrive at once, gets the same answer but adds and announces nothing.
  def create
    @chore = current_user.home.chores.new(chore_params.merge(created_by: current_user))
    @chore.assignee = current_user if @chore.personal
    return render(:new, status: :unprocessable_entity) unless @chore.valid?

    return add_as_done if params[:done].present?

    added = Home.find(current_user.home_id).with_lock do
      next false if just_added(@chore)

      @chore.save!
      Event.log!("chore_added", user: current_user, chore: @chore)
      true
    end
    if added
      notify_new_owner
      notify_others("#{current_user.display_name} added “#{@chore.title}”", except: [ current_user, @chore.assignee ])
    end
    redirect_to household_root_path, notice: "Added: #{@chore.title}#{someday_hint}", status: :see_other
  end

  def edit
    load_notes
  end

  def update
    @chore.assign_attributes(chore_params)
    if @chore.personal
      # Only your own or a free chore can become personal, or it would vanish for its owner.
      if @chore.assignee_id_in_database.in?([ nil, current_user.id ])
        @chore.assignee = current_user
      else
        @chore.restore_attributes(%w[personal assignee_id])
        @chore.errors.add(:base, "Only your own chores or ones up for grabs can be private")
      end
    end
    if @chore.errors.empty? && @chore.save
      Event.log!("chore_edited", user: current_user, chore: @chore)
      notify_new_owner if @chore.saved_change_to_assignee_id?
      redirect_to household_root_path, notice: "Saved: #{@chore.title}#{someday_hint}", status: :see_other
    else
      load_notes
      render :edit, status: :unprocessable_entity
    end
  end

  def destroy
    @chore.remove!
    Event.log!("chore_deleted", user: current_user, chore: @chore)
    redirect_to household_root_path(show: filter_param), notice: "Deleted: #{@chore.title}", status: :see_other
  end

  # The button sends how many times the chore had been done when the page was
  # shown, so a double tap or a second phone with an old page counts once.
  # It always counts for whoever taps Done; the Done page can change who did it.
  def complete
    done = @chore.with_lock do
      next false if @chore.done_at? || @chore.deleted_at? || (params[:seen].present? && params[:seen].to_i != @chore.completions.count)

      completion = @chore.complete!(current_user)
      Event.log!("chore_done", user: current_user, chore: @chore)
      completion
    end
    if done
      flash[:undo] = done.id
      notify_others(@chore.done_sentence(current_user.display_name))
    end
    notice = "#{done ? "Done" : "Already done"}: #{@chore.title}"
    redirect_to household_root_path(show: filter_param), notice: notice, status: :see_other
  end

  # Take a chore that is up for grabs, for this round (see Chore#taken). It only
  # ever takes: with an owner already there (a double tap, an old page) nothing
  # changes. Giving a chore away or letting it go is done from the menu, see assign.
  def claim
    return redirect_to(household_root_path(show: filter_param), status: :see_other) if @chore.personal

    @chore.with_lock do
      next if @chore.assignee_id || @chore.deleted_at?

      @chore.update!(assignee: current_user, taken: true)
      Event.log!("chore_claimed", user: current_user, chore: @chore)
    end
    redirect_to household_root_path(show: filter_param), notice: owner_notice, status: :see_other
  end

  # Give the chore to someone (or back to "up for grabs") from the avatar menu.
  # The new owner hears about it when it is not you. Unlike a claim this holds
  # for every round, also when you pick whoever had taken it.
  def assign
    return redirect_to(household_root_path(show: filter_param), status: :see_other) if @chore.personal

    assignee = params[:assignee_id].present? ? current_user.home.users.find(params[:assignee_id]) : nil
    if assignee == @chore.assignee
      @chore.update!(taken: false)
    else
      @chore.update!(assignee: assignee)
      Event.log!(assignee ? "chore_assigned" : "chore_released", user: current_user, chore: @chore,
                 summary: assignee && "#{@chore.title} (to #{assignee.display_name})")
      notify_new_owner
    end
    redirect_to household_root_path(show: filter_param), notice: owner_notice, status: :see_other
  end

  # Takes the date off an overdue one-off chore; the owner stays. Like assign,
  # for everyone who sees the chore, so a personal one only by its owner. The
  # old date travels with the message, so Undo can put it back.
  def someday
    old_date = @chore.with_lock do
      next unless @chore.postponable?

      date = @chore.due_on
      @chore.update!(due_on: nil)
      Event.log!("chore_edited", user: current_user, chore: @chore)
      date
    end
    flash[:undo_someday] = { "id" => @chore.id, "due_on" => old_date.iso8601 } if old_date
    notice = if old_date then @chore.personal ? "No date any more: #{@chore.title}" : "Moved to Someday: #{@chore.title}"
    else "Nothing changed: #{@chore.title}"
    end
    redirect_to household_root_path(show: filter_param), notice: notice, status: :see_other
  end

  # Only while the chore still has no date: one picked since then stays.
  def undo_someday
    date = Date.iso8601(params[:due_on].to_s) rescue nil
    back = @chore.with_lock do
      next false if date.nil? || @chore.due_on || @chore.done_at? || @chore.deleted_at?

      @chore.update!(due_on: date)
      Event.log!("chore_edited", user: current_user, chore: @chore)
      true
    end
    redirect_to household_root_path(show: filter_param), notice: "#{back ? "Date is back" : "Nothing changed"}: #{@chore.title}", status: :see_other
  end

  private

  # Added with Add a moment ago and not ticked yet? Then that one is ticked.
  def add_as_done
    added = false
    tick = Home.find(current_user.home_id).with_lock do
      next just_done(@chore) if just_done(@chore)

      if (twin = just_added(@chore))
        @chore = twin
      else
        @chore.save!
        Event.log!("chore_added", user: current_user, chore: @chore)
      end
      added = true
      @chore.complete!(current_user).tap { Event.log!("chore_done", user: current_user, chore: @chore) }
    end
    notify_others(@chore.done_sentence(current_user.display_name)) if added
    flash[:undo] = tick.id
    redirect_to household_root_path, notice: "Done: #{@chore.title}", status: :see_other
  end

  def set_chore
    @chore = Chore.visible_to(current_user).find(params[:id])
  end

  # Who does which chore now, also when the tap changed nothing. "I'll do it" on
  # a repeating chore counts for one round (see Chore#taken).
  def owner_notice
    who = if @chore.assignee.nil? then "Up for grabs"
    elsif @chore.assignee != current_user then "#{@chore.assignee.display_name} will do it"
    elsif @chore.repeating? && @chore.taken then "You'll do it this time"
    else "You'll do it"
    end
    "#{who}: #{@chore.title}"
  end

  # The Someday section is closed and at the end of the board: say where a chore
  # without a date went. Personal chores have their own section.
  def someday_hint
    ". It is under Someday" if @chore.due_on.nil? && !@chore.personal
  end

  def load_notes
    @notes = @chore.remarks.includes(:user, :attachments).order(:created_at, :id)
    @note = Note.new(chore: @chore)
  end

  # The same form sent again: every field equal, not only the title, so the same
  # task for another day or person is still added. So is a repeating chore that
  # was ticked in the meantime: that one has left the board.
  def just_added(chore)
    Chore.pending.where(form_values(chore)).where.missing(:completions).find_by(created_at: DOUBLE_TAP.ago..)
  end

  # The same for "Add as done": your tick on that chore. Ticking moved the date
  # of a repeating chore, so its first date is read from the tick.
  def just_done(chore)
    same = Chore.kept.where(form_values(chore).except("due_on")).where(created_at: DOUBLE_TAP.ago..)
    Completion.where(user: current_user, chore: same, previous_due_on: chore.due_on).last
  end

  def form_values(chore)
    chore.attributes.slice(*FORM_FIELDS.map(&:to_s), "home_id", "created_by_id")
  end

  # One plain sentence, no body: "Sam emptied the dishwasher". Personal
  # chores stay quiet.
  def notify_others(sentence, except: current_user)
    ids = @chore.audience(except: Array(except).compact).ids
    HouseholdPushJob.perform_later(ids, sentence, "", household_root_path) if ids.any?
  end

  # Whoever is given a chore hears about it, from the menu or from the form.
  def notify_new_owner
    owner = @chore.assignee
    return if owner.nil? || owner == current_user || @chore.personal

    HouseholdPushJob.perform_later([ owner.id ], "#{current_user.display_name} gave you “#{@chore.title}”", "", household_root_path)
  end

  def filter_param
    params[:show].presence_in(%w[mine free])
  end

  # The form asks one question, "who": nobody yet (blank), a member's id, or
  # "just_me" for a personal chore. Anything else is refused: ignoring it would
  # share, and announce, a chore that was perhaps meant to be private.
  def chore_params
    attrs = params.expect(chore: [ *FORM_FIELDS, :who ])
    unreadable = %w[who personal assignee_id].select { |key| params[:chore].key?(key) && !attrs.key?(key) }
    raise ActionController::BadRequest, "unreadable #{unreadable.to_sentence}" if unreadable.any?
    return attrs unless attrs.key?(:who)

    case who = attrs.delete(:who).to_s
    when "just_me" then attrs.merge(personal: true)
    when "", /\A\d+\z/ then attrs.merge(personal: false, assignee_id: who)
    else raise ActionController::BadRequest, "unknown who"
    end
  end
end
