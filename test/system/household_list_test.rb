require "application_system_test_case"
require_relative "../support/household_system_helper"

class HouseholdListTest < ApplicationSystemTestCase
  include HouseholdSystemHelper

  setup do
    @list = homes(:ours).lists.create!(name: "Groceries")
    25.times { |i| @list.items.create!(body: "Item #{i}") }
  end

  test "ticking after adding keeps the scroll position, and only adding opens the keyboard" do
    visit household_list_url(@list)
    assert_not add_field_focused?

    fill_in "Add to Groceries", with: "Honey"
    click_on "Add"
    assert_selector ".hh-flash", text: "Added: Honey"
    assert add_field_focused?, "the add field lost the keyboard"

    item = find(".hh-item", text: "Item 18")
    scroll_to item, align: :center
    before = scroll_y
    assert_operator before, :>, 300
    item.find("button[aria-label='Tick off Item 18']").click
    assert_selector ".hh-items--ticked", text: "Item 18"
    assert_in_delta before, scroll_y, 2

    fill_in "Add to Groceries", with: "Jam"
    click_on "Add"
    assert_selector ".hh-flash", text: "Added: Jam"
    click_on "All lists"
    assert_selector "h1", text: "Lists"
    click_on "Groceries"
    assert_selector "h1", text: "Groceries"
    assert_no_selector "html[data-turbo-preview]"
    assert_not add_field_focused?, "opening the list opened the keyboard"
  end

  private

  def add_field_focused?
    page.evaluate_script("document.activeElement.name === 'list_item[body]'")
  end
end
