# One time someone did a chore. Effort and planning are copied so the balance
# stays right when the chore is edited later.
class Completion < ApplicationRecord
  belongs_to :chore
  belongs_to :user, optional: true
  # Who had taken the chore for this round, when Done put it back up for grabs.
  belongs_to :taken_by, class_name: "User", optional: true

  # The Done page lists this many days; older ticks stay for the balance.
  RECENT_DAYS = 21

  validates :completed_on, presence: true

  # Ticks on chores the user may see, also on ones deleted since.
  scope :visible_to, ->(user) { where(chore: Chore.with_deleted_visible_to(user)) }
  scope :recent, -> { where(completed_on: RECENT_DAYS.days.ago.to_date..) }
end
