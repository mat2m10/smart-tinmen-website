require "application_system_test_case"
require_relative "../support/household_system_helper"

class HouseholdBoardTest < ApplicationSystemTestCase
  include HouseholdSystemHelper

  setup do
    12.times { |i| homes(:ours).chores.create!(title: "Chore #{i}", area: "Admin", due_on: Date.current + 1) }
    @last = homes(:ours).chores.create!(title: "Last one, with a title long enough to wrap over a few lines on a small phone", area: "Admin", due_on: Date.current + 2)
    visit household_root_url
  end

  test "after Done far down the page the message and Undo are on screen, and Undo works" do
    [ [ 390, 844 ], [ 375, 812 ], [ 320, 640 ] ].each do |width, height|
      phone(width, height)
      row = find("li.hh-swipe", text: @last.title)
      scroll_to row, align: :center
      assert_operator scroll_y, :>, 500
      row.click_on "Done"

      assert_selector ".hh-flash", text: "Done: Last one"
      assert_no_selector "li.hh-swipe", text: @last.title
      assert_operator scroll_y, :>, 500
      assert_message_on_screen(width, height)
      assert_selector "#hh-live", text: "Done: Last one", visible: :all

      scroll_to :bottom
      assert_operator edges(".hh-balance").last, :<=, edges(".hh-flash")[1], "the message hides the end of the page at #{width} px"

      within(".hh-flash") { click_on "Undo" }
      assert_selector "li.hh-swipe", text: @last.title
      assert_selector ".hh-flash", text: "Not done"
    end
  end

  test "Hand over opens the menu, changes nothing itself, and the choice is confirmed" do
    @last.update!(assignee: users(:alice))
    visit household_root_url
    row = find("li.hh-swipe", text: @last.title)
    row.click_on "Hand over"
    assert_selector "#assign-#{@last.id}", text: "Who will do"
    assert_equal users(:alice), @last.reload.assignee

    within("#assign-#{@last.id}") { click_on "Bob" }
    assert_selector ".hh-flash", text: "Now with Bob"
    assert_selector "#hh-live", text: "Now with Bob", visible: :all
    assert_equal users(:bob), @last.reload.assignee
  end

  test "the note box is one row until tapped, and posts text, a photo and a voice note" do
    _, top, _, bottom = edges(".hh-front-notes")
    assert_operator bottom - top, :<=, 48
    assert_no_field "note[body]"

    find("summary", text: "Write or record a note").click
    fill_in "note[body]", with: "Out of soap"
    attach_file "note[photos][]", file_fixture("photo.jpg"), make_visible: true
    assert_selector ".hh-previews img"
    click_on "Voice"
    assert_text(/Recording… 0:0[1-9]/)
    click_on "Post" # while still recording: stops, then sends
    assert_selector ".hh-flash", text: "Note added"

    note = Note.last
    assert_equal "Out of soap", note.body
    assert_equal %w[photo voice], note.attachments.map(&:kind).sort
    assert_current_path household_root_path
  end

  private

  def assert_message_on_screen(width, height)
    left, top, right, bottom = edges(".hh-flash")
    assert left >= 0 && top >= 0 && right <= width && bottom <= height, "message off screen at #{width} px"
    assert_operator right, :<=, edges(".hh-fab").first, "message overlaps the Add button at #{width} px"
    _, undo_top, _, undo_bottom = edges(".hh-flash button")
    assert_operator undo_bottom - undo_top, :>=, 44
  end
end
