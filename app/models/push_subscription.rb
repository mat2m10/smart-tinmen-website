# One phone or browser that agreed to receive household notifications.
class PushSubscription < ApplicationRecord
  belongs_to :user

  validates :endpoint, presence: true, uniqueness: true, format: { with: %r{\Ahttps://\S+\z} }
  validates :p256dh, :auth, presence: true

  # Someone's first phone, registered later in the day: the reminder starts
  # tomorrow, as when the switch is turned on (see User).
  after_save -> { user.update_columns(last_reminded_on: Date.current) }, if: lambda {
    saved_change_to_user_id? && user.morning_reminder && Household::MorningReminder.started_today? && user.push_subscriptions.where.not(id: id).none?
  }

  # Sends a notification to the given users' devices, each with that user's
  # badge count for the app icon. Devices that the push service no longer
  # knows are removed. A phone that is off gets it if it is back within ttl.
  # Returns how many were reached.
  def self.notify(users, title:, body:, path: "/household", ttl: 12.hours)
    keys = vapid_keys
    return 0 unless keys

    notification = { title: title.to_s.truncate(80), options: { body: body.to_s.truncate(240), data: { path: path }, icon: ActionController::Base.helpers.asset_path("android-192.png") } }
    messages = Hash.new { |hash, user| hash[user] = notification.merge(badge: user.badge_count).to_json }
    where(user: users).includes(:user).count do |subscription|
      WebPush.payload_send(message: messages[subscription.user], endpoint: subscription.endpoint, p256dh: subscription.p256dh, auth: subscription.auth,
                           vapid: keys, ttl: ttl.to_i, urgency: "normal", open_timeout: 5, read_timeout: 10)
      true
    rescue WebPush::ExpiredSubscription, WebPush::InvalidSubscription
      subscription.destroy
      false
    rescue StandardError => e # one bad device (network, TLS, malformed keys) must not stop the others
      Rails.logger.warn("Push to subscription #{subscription.id} failed: #{e.class}")
      false
    end
  end

  def self.vapid_keys
    public_key, private_key = ENV["VAPID_PUBLIC_KEY"].presence, ENV["VAPID_PRIVATE_KEY"].presence
    { subject: "https://smarttinmen.com", public_key: public_key, private_key: private_key } if public_key && private_key
  end
end
