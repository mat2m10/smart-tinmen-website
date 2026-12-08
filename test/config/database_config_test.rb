require "test_helper"

# ST-16b: production cancels slow statements, the release phase does not.
class DatabaseConfigTest < ActiveSupport::TestCase
  def production_variables(env = {})
    original = env.keys.index_with { |k| ENV[k] }
    env.each { |k, v| ENV[k] = v }
    yaml = ERB.new(Rails.root.join("config/database.yml").read).result
    YAML.safe_load(yaml, aliases: true).dig("production", "variables")
  ensure
    original.each { |k, v| ENV[k] = v }
  end

  test "production has a statement timeout by default" do
    assert_equal "5s", production_variables("DB_STATEMENT_TIMEOUT" => nil)["statement_timeout"]
  end

  test "the timeout can be lifted through DB_STATEMENT_TIMEOUT" do
    assert_equal 0, production_variables("DB_STATEMENT_TIMEOUT" => "0")["statement_timeout"]
  end

  test "the release phase migrates without a statement timeout" do
    release = Rails.root.join("Procfile").read.lines.find { |l| l.start_with?("release:") }
    assert_equal "release: DB_STATEMENT_TIMEOUT=0 bin/rails db:migrate", release.strip
  end
end
