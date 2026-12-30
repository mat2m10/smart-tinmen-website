module HouseholdHelper
  # The fields of the chore form that show their own error, top to bottom.
  WHO_ERRORS = %i[assignee personal base].freeze # all shown under "Who will do it"
  FOLDED_CHORE_FIELDS = %i[room due_time repeat_unit repeat_every effort].freeze
  CHORE_FORM_FIELDS = [ :title, *WHO_ERRORS, :due_on, :area, *FOLDED_CHORE_FIELDS ].freeze

  def due_label(chore, today = Date.current)
    [ due_day_label(chore, today), chore.due_time ].compact.join(" ")
  end

  def due_day_label(chore, today)
    return "No date" unless chore.due_on

    days = (chore.due_on - today).to_i
    if days < -1 then "since #{chore.due_on.strftime("%-d\u00a0%b")}"
    elsif days == -1 then "Yesterday"
    elsif days.zero? then "Today"
    elsif days == 1 then "Tomorrow"
    elsif days < 7 then chore.due_on.strftime("%A")
    else chore.due_on.strftime("%-d %b %Y")
    end
  end

  def agenda_day_label(date, today = Date.current)
    prefix = { 0 => "Today", 1 => "Tomorrow" }[(date - today).to_i]
    [ prefix, date.strftime(prefix ? "%a %-d %b" : "%A %-d %b") ].compact.join(" · ")
  end

  # Answers to "Who will do it". Someone else's chore can't become private, or it
  # would vanish for them (ChoresController#update refuses that too).
  def chore_who_options(chore)
    others = current_user.home.users.where.not(id: current_user.id).order(:name, :email)
    options = [ [ "Up for grabs", "" ], [ "Me", current_user.id.to_s ], *others.map { |user| [ user.display_name, user.id.to_s ] } ]
    options << [ "Private: only I see it", "just_me" ] if chore.assignee_id_in_database.in?([ nil, current_user.id ])
    options
  end

  # The chip that is on. An owner who has left the home has none: up for grabs.
  def chosen_who(chore)
    return "just_me" if chore.personal

    chore.assignee_id.to_s.then { |id| chore_who_options(chore).any? { |_, value| value == id } ? id : "" }
  end

  # Open when something in there differs from a new chore, or is wrong.
  def more_options_open?(chore)
    chore.room.present? || chore.due_time.present? || chore.repeating? || chore.effort != 1 || chore.planning ||
      chore.notes.present? || chore_error_fields(chore).intersect?(FOLDED_CHORE_FIELDS)
  end

  def chore_error_fields(chore)
    CHORE_FORM_FIELDS.select { |field| chore.errors.include?(field) }
  end

  def chore_field_error(chore, field, label = nil)
    return unless (message = chore.errors[field].first)

    tag.p([ label, message ].compact.join(" "), id: "chore_#{field}_error", class: "hh-errors hh-errors--field", role: "alert")
  end

  # Ties a field to its message; the first wrong field gets the focus, which
  # also scrolls it into view.
  def chore_error_attributes(chore, field, label: nil)
    return { aria: { label: label } } unless chore.errors.include?(field)

    { autofocus: chore_error_fields(chore).first == field, aria: { label: label, invalid: true, describedby: "chore_#{field}_error" } }
  end

  # Sets --hh-person to the member's own colour; without one the CSS falls back to neutral.
  def person_style(user)
    "--hh-person: #{user.color}" if user&.color
  end

  # The member's photo when they have one, else their initial on their colour.
  # Without a title it is decoration next to the name, so screen readers skip it.
  def avatar(user, small: false, title: user&.display_name)
    content = user&.photo? ? image_tag(household_avatar_path(user, v: user.updated_at.to_i), alt: "", loading: "lazy") : (user&.initial || "?")
    tag.span(content, class: [ "hh-avatar", ("hh-avatar--small" if small), ("hh-avatar--photo" if user&.photo?) ], style: person_style(user),
             title: title, aria: { hidden: (true unless title) })
  end
end
