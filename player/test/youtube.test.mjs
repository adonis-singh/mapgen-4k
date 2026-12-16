import { test } from 'node:test'
import assert from 'node:assert/strict'
import { videoId } from '../cloud/youtube.mjs'

test('single-video imports keep only the video ID', () => {
  const id = 'MnYcgUOvU-Y'
  for (const link of [
    'https://music.youtube.com/watch?v=' + id + '&list=example',
    'www.youtube.com/watch?t=11&v=' + id,
    'youtu.be/' + id + '?si=example',
    'https://m.youtube.com/shorts/' + id,
    'https://youtube.com/embed/' + id,
  ])
    assert.equal(videoId(link), id)
  for (const link of [
    undefined,
    42,
    '',
    'youtube.com/playlist?list=example',
    'youtube.com/watch?v=short',
    'https://example.org/watch?v=' + id,
    'https://youtu.be/' + id + '/extra',
  ])
    assert.equal(videoId(link), null)
})
