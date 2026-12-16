# Answers 400 when the client address headers contradict each other (ST-26).
#
# With a request carrying e.g. both `Forwarded: for=1.2.3.4` and
# `X-Forwarded-For: 5.6.7.8`, `request.remote_ip` raises
# ActionDispatch::RemoteIp::IpSpoofAttackError. Rails' request logger calls it
# for every request before the app runs, outside ShowExceptions, so any path
# answered with a bare 500. This middleware sits between ActionDispatch::RemoteIp
# and Rails::Rack::Logger, computes the address once and turns that error into
# a plain 400. It does not change which address is trusted: requests whose
# headers agree get the same remote_ip as before (the rate limit in
# CountsController keys on it), and we never fall back to a client header.
class RejectConflictingClientIp
  def initialize(app)
    @app = app
  end

  def call(env)
    ActionDispatch::Request.new(env).remote_ip
    @app.call(env)
  rescue ActionDispatch::RemoteIp::IpSpoofAttackError
    [ 400, { "content-type" => "text/plain; charset=utf-8" }, [ "Bad Request\n" ] ]
  end
end
