const freshLanguage = (() => {
  const copy = {
    homeLabel: ["Fresh home", "Главная Fresh"],
    navigation: ["Main navigation", "Главная навигация"],
    main: ["Main", "Главная"],
    language: ["Language", "Язык"],
    theme: ["Color theme", "Цветовая тема"],
    light: ["Light theme", "Светлая тема"],
    dark: ["Dark theme", "Тёмная тема"],
    description: ["Fresh identifies and counts fruits in photos, videos and live camera feeds.", "Fresh распознаёт и считает фрукты на фото, видео и в кадре камеры."],
    heroDescription: ["Upload a photo, and the app will display the detected objects, their location, and their quantity.", "Загрузите фото. Fresh покажет, какие фрукты на нём есть, где они находятся и сколько их."],
    start: ["Start recognition", "Начать распознавание"],
    photoIntro1: ["Upload an image of the fruit to start recognition. Our system will analyze the photo,", "Загрузите фото с фруктами."],
    photoIntro2: ["determine the type of product, and display the result in just a few seconds. JPEG and PNG formats are supported.", "Fresh определит их вид и количество. Поддерживаются JPEG и PNG."],
    videoIntro: ["Select an MP4 or WebM video to get started.", "Выберите ролик в формате MP4 или WebM."],
    liveIntro: ["Turn on the camera to see the live feed.", "Включите камеру, чтобы увидеть изображение в реальном времени."],
    recognitionMode: ["Recognition mode", "Режим распознавания"],
    overlayRate: ["Overlay", "Разметка"],
    photo: ["Photo", "Фото"],
    video: ["Video", "Видео"],
    live: ["Live", "Камера"],
    dropPhoto: ["Drag an image here or select a file.", "Перетащите фото сюда или выберите файл."],
    dropVideo: ["Drag a video here or select a file.", "Перетащите видео сюда или выберите файл."],
    enableCamera: ["Allow camera access to start.", "Разрешите доступ к камере для запуска."],
    secureCamera: ["Open Fresh over HTTPS or on localhost to use the camera.", "Камера доступна при открытии Fresh по HTTPS или на localhost."],
    cameraUnavailable: ["Camera access is unavailable in this browser.", "В этом браузере камера недоступна."],
    selectPhoto: ["Select an image", "Выбрать фото"],
    selectVideo: ["Select a video", "Выбрать видео"],
    startCamera: ["Start camera", "Включить камеру"],
    openingCamera: ["Starting camera…", "Камера запускается…"],
    stopCamera: ["Stop camera", "Выключить камеру"],
    cameraOn: ["Live detection", "Распознавание с камеры"],
    freezeFrame: ["Freeze frame", "Стоп-кадр"],
    resumeCamera: ["Resume live", "Продолжить Live"],
    cameraPreview: ["Camera preview", "Предпросмотр с камеры"],
    livePending: ["Live detection will be available when the camera API is connected.", "Распознавание с камеры появится после подключения API."],
    cameraOff: ["The camera has stopped.", "Камера отключилась."],
    cameraDenied: ["Allow camera access in your browser and try again.", "Разрешите доступ к камере в браузере и попробуйте снова."],
    cameraError: ["The camera could not be opened.", "Не удалось включить камеру."],
    example: ["Use example photo", "Попробовать на примере"],
    loadingExample: ["Loading example…", "Загружаем пример…"],
    exampleError: ["The example photo could not be opened.", "Не удалось открыть фото для примера."],
    analysis: ["Fruit analysis", "Анализ фруктов"],
    highlighting: ["Object highlighting", "Вид выделения"],
    boxes: ["Boxes", "Рамки"],
    masks: ["Color masks", "Выделение цветом"],
    replacePhoto: ["Upload a new photo", "Загрузить новое фото"],
    replaceVideo: ["Upload a new video", "Загрузить новое видео"],
    photoHint: ["JPEG or PNG, up to 12 MB.", "JPEG или PNG, до 12 МБ."],
    videoHint: ["MP4, WebM, or another format your browser plays.", "MP4, WebM или другой формат, который воспроизводит браузер."],
    detectedFrame: ["Frame with fruit detections", "Кадр с найденными фруктами"],
    videoPosition: ["Video position", "Позиция в видео"],
    playVideo: ["Play", "Пуск"],
    pauseVideo: ["Pause", "Пауза"],
    videoAnalyzing: ["Video detection", "Распознавание на видео"],
    videoPaused: ["Paused", "На паузе"],
    results: ["Test results", "Результаты"],
    calorieTitle: ["Nutrition", "Калории и БЖУ"],
    calorieMode: ["Weight source", "Способ расчёта веса"],
    calorieEstimate: ["Estimate", "Оценить"],
    calorieManual: ["Per fruit", "Вес каждого"],
    calorieDish: ["Whole dish", "Вес блюда"],
    calorieDishWeight: ["Edible weight of the dish", "Вес съедобной части блюда"],
    calorieTotal: ["Total", "Итого"],
    calorieUnit: ["kcal", "ккал"],
    calorieProtein: ["Protein", "Белки"],
    calorieFat: ["Fat", "Жиры"],
    calorieCarbs: ["Carbs", "Углеводы"],
    gramsUnit: ["g", "г"],
    fruitWeight: ["Edible weight in grams", "Вес съедобной части в граммах"],
    calorieEstimateNote: ["Estimates use the edible weight of a medium fruit.", "Оценка по весу съедобной части среднего плода."],
    calorieManualNote: ["The total uses the edible weight you entered.", "В расчёте используется введённый вес съедобной части."],
    calorieWeightRequired: ["Enter the weight of each checked fruit to see the total.", "Введи вес каждого отмеченного плода, чтобы получить итог."],
    calorieDishRequired: ["Enter the combined edible weight of the checked fruits.", "Введи общий вес съедобной части отмеченных фруктов."],
    calorieDishSelect: ["Check the fruits included in the dish.", "Отметь фрукты, которые входят в блюдо."],
    calorieDishNote: ["The total weight is split among checked fruits in proportion to their typical serving weights.", "Общий вес распределяется между отмеченными фруктами пропорционально средним порциям."],
    calorieNoReference: ["No reference data", "Нет данных"],
    calorieReference: ["USDA · per 100 g", "USDA · на 100 г"],
    hideAnnotation: ["Hide annotation", "Скрыть разметку"],
    restoreAnnotations: ["Restore hidden annotations", "Вернуть скрытую разметку"],
    moreAnnotationLabels: ["More fruit labels", "Остальные подписи фруктов"],
    retry: ["Try again", "Попробовать снова"],
    fruitFilter: ["Fruit filter", "Показывать фрукты"],
    allFruits: ["All fruits", "Все фрукты"],
    otherFruits: ["Other fruits", "Остальные фрукты"],
    apple: ["apple", "яблоко"],
    banana: ["banana", "банан"],
    pear: ["pear", "груша"],
    orange: ["orange", "апельсин"],
    apples: ["Apples", "Яблоки"],
    bananas: ["Bananas", "Бананы"],
    pears: ["Pears", "Груши"],
    oranges: ["Oranges", "Апельсины"],
    statistics: ["Statistics", "Статистика"],
    mySavedResults: ["My saved results", "Мои сохранённые результаты"],
    mySavedFruits: ["Fruits in my history", "Фруктов в моей истории"],
    sharedSavedResults: ["Saved in the shared gallery", "Сохранено в общей галерее"],
    sharedSavedFruits: ["Fruits in the shared results", "Фруктов в общих результатах"],
    evaluationPhotos: ["Test photos", "Фото в тестовой выборке"],
    evaluationObjects: ["Annotated test objects", "Размечено объектов на тесте"],
    evaluationMetric: ["How AP is measured", "Как считается AP"],
    evaluationMetricInfo: ["AP compares predictions with human annotations at IoU thresholds from 0.50 to 0.95. mAP averages AP across the four classes.", "AP сравнивает предсказания с ручной разметкой при порогах IoU от 0,50 до 0,95. mAP усредняет AP по четырём классам."],
    modelEvaluation: ["Model evaluation", "Проверка модели"],
    evaluationDataset: ["RF-DETR-Seg Medium on held-out photos with mild noise.", "RF-DETR-Seg Medium на отложенных фото с лёгким шумом."],
    boxMeanAp: ["Box mAP", "mAP рамок"],
    maskMeanAp: ["Mask mAP", "mAP масок"],
    boxApByClass: ["Box AP by class", "AP рамок по классам"],
    selectedPhoto: ["Selected photo", "Выбранное фото"],
    photoWithBoxes: ["Photo with boxes around the detected fruits", "Фото с рамками вокруг найденных фруктов"],
    photoWithMasks: ["Photo with detected fruits highlighted in color", "Фото с цветным выделением найденных фруктов"],
    choosePhotoType: ["Choose a JPEG or PNG image.", "Выберите фото в формате JPEG или PNG."],
    chooseVideoType: ["Choose a video file.", "Выберите видеофайл."],
    tooLarge: ["Choose a file up to 12 MB.", "Выберите файл размером до 12 МБ."],
    fileError: ["This file could not be opened.", "Не удалось открыть файл."],
    videoError: ["This video could not be played.", "Не удалось воспроизвести видео."],
    videoReady: ["Video preview ready.", "Видео готово к просмотру."],
    videoPending: ["Video detection will be available when the video API is connected.", "Распознавание на видео появится после подключения API."],
    recognizing: ["Recognizing fruit…", "Распознаём фрукты…"],
    recognitionError: ["Recognition is unavailable. Try again in a moment.", "Распознавание временно недоступно. Попробуйте ещё раз."],
    unavailableFilter: ["Switch to Boxes to see only the selected fruits.", "Чтобы увидеть только выбранные фрукты, включите режим «Рамки»."],
    noClasses: ["Choose a fruit class to display.", "Выберите, какие фрукты показать."],
    noFruit: ["No matching fruits detected.", "Фрукты выбранных видов не найдены."]
  };

  const fruitNames = new Map([
    ["apricot", "абрикос"], ["avocado", "авокадо"], ["blackberry", "ежевика"],
    ["blueberry", "голубика"], ["cantaloupe", "дыня"], ["cherry", "вишня"],
    ["coconut", "кокос"], ["cranberry", "клюква"], ["date", "финик"],
    ["dragon fruit", "питахайя"], ["fig", "инжир"], ["grape", "виноград"],
    ["grapefruit", "грейпфрут"], ["guava", "гуава"], ["kiwi", "киви"],
    ["lemon", "лимон"], ["lime", "лайм"], ["lychee", "личи"],
    ["mandarin", "мандарин"], ["mango", "манго"], ["melon", "дыня"],
    ["nectarine", "нектарин"], ["papaya", "папайя"], ["passion fruit", "маракуйя"],
    ["peach", "персик"], ["persimmon", "хурма"], ["pineapple", "ананас"],
    ["plum", "слива"], ["pomegranate", "гранат"], ["quince", "айва"],
    ["raspberry", "малина"], ["strawberry", "клубника"], ["tangerine", "мандарин"],
    ["tomato", "помидор"], ["watermelon", "арбуз"], ["winter melon", "зимняя дыня"]
  ]);

  let language = "en";
  const russianPlural = new Intl.PluralRules("ru");

  function text(key) {
    const translation = copy[key] || window.freshAccountCopy?.[key];
    return translation?.[language === "ru" ? 1 : 0] || key;
  }

  function fruitName(key) {
    if (["apple", "banana", "pear", "orange"].includes(key)) return text(key);
    return language === "ru" ? fruitNames.get(key) || key : key;
  }

  function resolveFruit(label) {
    const key = label.trim().toLowerCase().replace(/\s+/g, " ");
    for (const [name, russian] of [["apple", "яблоко"], ["banana", "банан"], ["pear", "груша"], ["orange", "апельсин"], ...fruitNames]) {
      if (key === russian || key === name) return name;
    }
    for (const [name, english, russian] of [["apple", "apples", "яблоки"], ["banana", "bananas", "бананы"], ["pear", "pears", "груши"], ["orange", "oranges", "апельсины"]]) {
      if (key === english || key === russian) return name;
    }
    return key;
  }

  function set(value) {
    language = value === "ru" ? "ru" : "en";
    document.documentElement.lang = language;
    for (const element of document.querySelectorAll("[data-copy]")) {
      element.textContent = text(element.dataset.copy);
    }
    for (const element of document.querySelectorAll("[data-label]")) {
      element.setAttribute("aria-label", text(element.dataset.label));
    }
    for (const element of document.querySelectorAll("[data-placeholder]")) {
      element.placeholder = text(element.dataset.placeholder);
    }
    const description = document.querySelector("[data-description]");
    description.content = text(description.dataset.description);
    for (const button of document.querySelectorAll("[data-language]")) {
      button.setAttribute("aria-pressed", String(button.dataset.language === language));
    }
  }

  function detectionCount(amount) {
    if (!amount) return text("noFruit");
    if (language === "en") return amount === 1 ? "1 fruit detected." : `${amount} fruits detected.`;
    switch (russianPlural.select(amount)) {
      case "one": return `Найден ${amount} фрукт.`;
      case "few": return `Найдено ${amount} фрукта.`;
      default: return `Найдено ${amount} фруктов.`;
    }
  }

  return {set, text, detectionCount, fruitName, resolveFruit};
})();
