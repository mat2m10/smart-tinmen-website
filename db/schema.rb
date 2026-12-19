# This file is auto-generated from the current state of the database. Instead
# of editing this file, please use the migrations feature of Active Record to
# incrementally modify your database, and then regenerate this schema definition.
#
# This file is the source Rails uses to define your schema when running `bin/rails
# db:schema:load`. When creating a new database, `bin/rails db:schema:load` tends to
# be faster and is potentially less error prone than running all of your
# migrations from scratch. Old migrations may fail to apply correctly if those
# migrations use external dependencies or application code.
#
# It's strongly recommended that you check this file into your version control system.

ActiveRecord::Schema[8.1].define(version: 2026_12_19_210100) do
  # These are extensions that must be enabled in order to support this database
  enable_extension "pg_catalog.plpgsql"

  create_table "attachments", force: :cascade do |t|
    t.bigint "note_id", null: false
    t.string "kind", null: false
    t.string "content_type", null: false
    t.integer "byte_size", null: false
    t.binary "data", null: false
    t.text "transcript"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.index ["note_id"], name: "index_attachments_on_note_id"
  end

  create_table "chores", force: :cascade do |t|
    t.string "area", default: "Home & repairs", null: false
    t.bigint "assignee_id"
    t.datetime "created_at", null: false
    t.bigint "created_by_id"
    t.datetime "done_at"
    t.date "due_on"
    t.integer "effort", default: 1, null: false
    t.boolean "fixed_schedule", default: false, null: false
    t.text "notes"
    t.boolean "planning", default: false, null: false
    t.integer "repeat_every", default: 1, null: false
    t.string "repeat_unit", default: "none", null: false
    t.string "room"
    t.string "title", null: false
    t.datetime "updated_at", null: false
    t.string "due_time", limit: 5
    t.boolean "personal", default: false, null: false
    t.bigint "home_id", null: false
    t.datetime "deleted_at"
    t.boolean "taken", default: false, null: false
    t.index ["assignee_id"], name: "index_chores_on_assignee_id"
    t.index ["created_by_id"], name: "index_chores_on_created_by_id"
    t.index ["done_at"], name: "index_chores_on_done_at"
    t.index ["due_on"], name: "index_chores_on_due_on"
    t.index ["home_id"], name: "index_chores_on_home_id"
  end

  create_table "completions", force: :cascade do |t|
    t.bigint "chore_id", null: false
    t.date "completed_on", null: false
    t.datetime "created_at", null: false
    t.integer "effort", default: 1, null: false
    t.boolean "planning", default: false, null: false
    t.date "previous_due_on"
    t.datetime "updated_at", null: false
    t.bigint "user_id"
    t.bigint "taken_by_id"
    t.index ["chore_id"], name: "index_completions_on_chore_id"
    t.index ["completed_on"], name: "index_completions_on_completed_on"
    t.index ["taken_by_id"], name: "index_completions_on_taken_by_id"
    t.index ["user_id"], name: "index_completions_on_user_id"
  end

  create_table "daily_counts", force: :cascade do |t|
    t.date "day", null: false
    t.string "key", null: false
    t.integer "count", default: 0, null: false
    t.index ["day", "key"], name: "index_daily_counts_on_day_and_key", unique: true
  end

  create_table "events", force: :cascade do |t|
    t.string "action", null: false
    t.bigint "user_id"
    t.boolean "by_claude", default: false, null: false
    t.bigint "chore_id"
    t.bigint "note_id"
    t.string "summary"
    t.datetime "created_at", null: false
    t.bigint "home_id", null: false
    t.index ["home_id"], name: "index_events_on_home_id"
    t.index ["user_id"], name: "index_events_on_user_id"
  end

  create_table "homes", force: :cascade do |t|
    t.boolean "assistant", default: false, null: false
    t.datetime "created_at", null: false
    t.bigint "created_by_id"
    t.datetime "invite_expires_at"
    t.string "invite_token"
    t.string "name", null: false
    t.datetime "updated_at", null: false
    t.index ["assistant"], name: "index_homes_on_the_assistant_home", unique: true, where: "assistant"
    t.index ["created_by_id"], name: "index_homes_on_created_by_id"
    t.index ["invite_token"], name: "index_homes_on_invite_token", unique: true
  end

  create_table "list_items", force: :cascade do |t|
    t.bigint "added_by_id"
    t.string "body", null: false
    t.datetime "checked_at"
    t.datetime "created_at", null: false
    t.bigint "list_id", null: false
    t.datetime "updated_at", null: false
    t.index ["added_by_id"], name: "index_list_items_on_added_by_id"
    t.index ["list_id"], name: "index_list_items_on_list_id"
  end

  create_table "lists", force: :cascade do |t|
    t.datetime "created_at", null: false
    t.bigint "home_id", null: false
    t.string "name", null: false
    t.datetime "updated_at", null: false
    t.index ["home_id"], name: "index_lists_on_home_id"
  end

  create_table "notes", force: :cascade do |t|
    t.bigint "chore_id"
    t.bigint "user_id"
    t.boolean "from_claude", default: false, null: false
    t.text "body"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.bigint "home_id", null: false
    t.index ["chore_id"], name: "index_notes_on_chore_id"
    t.index ["created_at"], name: "index_notes_on_created_at"
    t.index ["home_id"], name: "index_notes_on_home_id"
    t.index ["user_id"], name: "index_notes_on_user_id"
  end

  create_table "push_subscriptions", force: :cascade do |t|
    t.bigint "user_id", null: false
    t.string "endpoint", null: false
    t.string "p256dh", null: false
    t.string "auth", null: false
    t.string "user_agent"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.index ["endpoint"], name: "index_push_subscriptions_on_endpoint", unique: true
    t.index ["user_id"], name: "index_push_subscriptions_on_user_id"
  end

  create_table "users", force: :cascade do |t|
    t.string "avatar_url"
    t.string "color"
    t.datetime "created_at", null: false
    t.string "email", null: false
    t.string "name"
    t.string "nickname"
    t.binary "photo"
    t.string "photo_type"
    t.datetime "updated_at", null: false
    t.bigint "home_id"
    t.boolean "morning_reminder", default: false, null: false
    t.date "last_reminded_on"
    t.index ["email"], name: "index_users_on_email", unique: true
    t.index ["home_id"], name: "index_users_on_home_id"
  end

  add_foreign_key "attachments", "notes", on_delete: :cascade
  add_foreign_key "chores", "homes"
  add_foreign_key "chores", "users", column: "assignee_id"
  add_foreign_key "chores", "users", column: "created_by_id"
  add_foreign_key "completions", "chores"
  add_foreign_key "completions", "users"
  add_foreign_key "completions", "users", column: "taken_by_id", on_delete: :nullify
  add_foreign_key "events", "homes"
  add_foreign_key "events", "users", on_delete: :nullify
  add_foreign_key "homes", "users", column: "created_by_id", on_delete: :nullify
  add_foreign_key "list_items", "lists", on_delete: :cascade
  add_foreign_key "list_items", "users", column: "added_by_id", on_delete: :nullify
  add_foreign_key "lists", "homes"
  add_foreign_key "notes", "chores", on_delete: :nullify
  add_foreign_key "notes", "homes"
  add_foreign_key "notes", "users", on_delete: :nullify
  add_foreign_key "push_subscriptions", "users", on_delete: :cascade
  add_foreign_key "users", "homes"
end
