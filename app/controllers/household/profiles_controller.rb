# Your own profile: the name and colour the household sees. It belongs to the
# site account (User), so other apps on the site can show it too.
class Household::ProfilesController < Household::BaseController
  def show
  end

  def update
    if current_user.update(params.expect(user: %i[nickname color photo_upload remove_photo morning_reminder]))
      redirect_to household_profile_path, notice: saved_notice, status: :see_other
    else
      # Show the saved values again, not the refused ones.
      current_user.restore_attributes(%w[color photo photo_type])
      render :show, status: :unprocessable_entity
    end
  end

  private

  def saved_notice
    return "Profile saved" unless params[:user].key?(:morning_reminder)

    return "Morning reminder is off" unless current_user.morning_reminder
    return "Morning reminder is on" if current_user.push_subscriptions.any?

    "Morning reminder is on, but it can't reach you yet: turn on notifications on your phone too"
  end
end
