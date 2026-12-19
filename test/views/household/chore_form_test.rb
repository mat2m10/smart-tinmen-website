require "test_helper"

class Household::ChoreFormViewTest < ActionView::TestCase
  helper HouseholdHelper

  test "an error on personal shows under Who will do it and gets the focus" do
    user = users(:alice)
    view.define_singleton_method(:current_user) { user }
    chore = chores(:toilet).tap { |c| c.assign_attributes(personal: true, assignee: user) }
    chore.errors.add(:personal, "Stays shared.")
    render partial: "household/chores/form", locals: { chore: chore }

    assert_select ".hh-who #chore_personal_error[role=alert]", "Stays shared."
    assert_select ".hh-errors", 1
    assert_select ".hh-who input[value=just_me][checked][autofocus]"
  end
end
