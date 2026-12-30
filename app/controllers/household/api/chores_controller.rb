class Household::Api::ChoresController < Household::Api::BaseController
  FIELDS = %i[title notes area room due_on due_time repeat_unit repeat_every fixed_schedule effort planning personal assignee_email].freeze

  def index
    chores = params[:include_done] == "true" ? @home.chores.kept : @home.chores.pending
    render json: chores.includes(:assignee, :completions).order(:due_on, :title).map(&:as_api_json)
  end

  def create
    save(@home.chores.new, :created)
  end

  def update
    save(@home.chores.kept.find(params[:id]), :ok)
  end

  # Ticks a chore off for whoever said they did it ("I did the laundry"), on
  # the day they did it. A one-off chore that is already done counts once.
  def complete
    chore = @home.chores.kept.find(params[:id])
    attrs = params.expect(completion: %i[by on])
    doer = @home.users.find_by(email: attrs[:by].to_s.strip.downcase)
    return render json: { errors: [ "Unknown by" ] }, status: :unprocessable_entity unless doer

    on = attrs[:on].present? ? (Date.iso8601(attrs[:on]) rescue nil) : Date.current
    return render json: { errors: [ "on must be a date, not in the future" ] }, status: :unprocessable_entity if on.nil? || on > Date.current

    done = chore.with_lock do
      next false if chore.done_at? || chore.deleted_at?

      chore.complete!(doer, on: on)
      Event.log!("chore_done", by_claude: true, chore: chore, summary: "#{chore.title} (done by #{doer.display_name})")
      true
    end
    return render json: { errors: [ "Already done" ] }, status: :unprocessable_entity unless done

    render json: chore.reload.as_api_json
  end

  private

  def save(chore, status)
    attrs = params.expect(chore: FIELDS).to_h
    if attrs.key?("assignee_email")
      email = attrs.delete("assignee_email")
      chore.assignee = email.present? ? @home.users.find_by(email: email.strip.downcase) : nil
      chore.taken = false # named here means for every round, also when they had taken it
      return render json: { errors: [ "Unknown assignee_email" ] }, status: :unprocessable_entity if email.present? && chore.assignee.nil?
    end

    if chore.update(attrs)
      Event.log!(status == :created ? "chore_added" : "chore_edited", by_claude: true, chore: chore)
      render json: chore.as_api_json, status: status
    else
      render json: { errors: chore.errors.full_messages }, status: :unprocessable_entity
    end
  end
end
