把你想作为背景音乐的 mp3 文件放进这个目录。
然后在 site.config.js 里把这行：

    music: "",

改成（假设文件叫 my-song.mp3）：

    music: "music/my-song.mp3",
    musicTitle: "我最喜欢的歌",

保存后重新上传到 GitHub，所有访客打开网站就会听到这首歌。
注意：音乐文件名尽量用英文，不要用中文和空格，避免链接出错。
