export default {
  fetch(request, env) {
    return env.GENERATOR.fetch(request)
  },
}
