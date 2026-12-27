CREATE TABLE IF NOT EXISTS olist_customers_dataset (
    customer_id TEXT PRIMARY KEY,
    customer_unique_id TEXT NOT NULL,
    customer_zip_code_prefix TEXT,
    customer_city TEXT,
    customer_state TEXT
);

CREATE TABLE IF NOT EXISTS olist_sellers_dataset (
    seller_id TEXT PRIMARY KEY,
    seller_zip_code_prefix TEXT,
    seller_city TEXT,
    seller_state TEXT
);

CREATE TABLE IF NOT EXISTS product_category_name_translation (
    product_category_name TEXT PRIMARY KEY,
    product_category_name_english TEXT
);

CREATE TABLE IF NOT EXISTS olist_products_dataset (
    product_id TEXT PRIMARY KEY,
    -- The source translation file omits two categories, so this lookup is unconstrained.
    product_category_name TEXT,
    product_name_lenght INTEGER,
    product_description_lenght INTEGER,
    product_photos_qty INTEGER,
    product_weight_g INTEGER,
    product_length_cm INTEGER,
    product_height_cm INTEGER,
    product_width_cm INTEGER
);

CREATE TABLE IF NOT EXISTS olist_orders_dataset (
    order_id TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL REFERENCES olist_customers_dataset(customer_id),
    order_status TEXT,
    order_purchase_timestamp TIMESTAMP,
    order_approved_at TIMESTAMP,
    order_delivered_carrier_date TIMESTAMP,
    order_delivered_customer_date TIMESTAMP,
    order_estimated_delivery_date TIMESTAMP
);

CREATE TABLE IF NOT EXISTS olist_order_items_dataset (
    order_id TEXT NOT NULL REFERENCES olist_orders_dataset(order_id),
    order_item_id INTEGER NOT NULL,
    product_id TEXT NOT NULL REFERENCES olist_products_dataset(product_id),
    seller_id TEXT NOT NULL REFERENCES olist_sellers_dataset(seller_id),
    shipping_limit_date TIMESTAMP,
    price NUMERIC(12, 2),
    freight_value NUMERIC(12, 2),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE IF NOT EXISTS olist_order_payments_dataset (
    order_id TEXT NOT NULL REFERENCES olist_orders_dataset(order_id),
    payment_sequential INTEGER NOT NULL,
    payment_type TEXT,
    payment_installments INTEGER,
    payment_value NUMERIC(12, 2),
    PRIMARY KEY (order_id, payment_sequential)
);

CREATE TABLE IF NOT EXISTS olist_order_reviews_dataset (
    review_id TEXT NOT NULL,
    order_id TEXT NOT NULL REFERENCES olist_orders_dataset(order_id),
    review_score INTEGER,
    review_comment_title TEXT,
    review_comment_message TEXT,
    review_creation_date TIMESTAMP,
    review_answer_timestamp TIMESTAMP,
    PRIMARY KEY (review_id, order_id)
);

CREATE TABLE IF NOT EXISTS olist_geolocation_dataset (
    geolocation_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    geolocation_zip_code_prefix TEXT,
    geolocation_lat NUMERIC(12, 8),
    geolocation_lng NUMERIC(12, 8),
    geolocation_city TEXT,
    geolocation_state TEXT
);

CREATE INDEX IF NOT EXISTS idx_customers_unique_id
    ON olist_customers_dataset (customer_unique_id);
CREATE INDEX IF NOT EXISTS idx_customers_zip_prefix
    ON olist_customers_dataset (customer_zip_code_prefix);
CREATE INDEX IF NOT EXISTS idx_sellers_zip_prefix
    ON olist_sellers_dataset (seller_zip_code_prefix);
CREATE INDEX IF NOT EXISTS idx_products_category
    ON olist_products_dataset (product_category_name);
CREATE INDEX IF NOT EXISTS idx_orders_customer
    ON olist_orders_dataset (customer_id);
CREATE INDEX IF NOT EXISTS idx_orders_purchase_timestamp
    ON olist_orders_dataset (order_purchase_timestamp);
CREATE INDEX IF NOT EXISTS idx_order_items_product
    ON olist_order_items_dataset (product_id);
CREATE INDEX IF NOT EXISTS idx_order_items_seller
    ON olist_order_items_dataset (seller_id);
CREATE INDEX IF NOT EXISTS idx_order_payments_order
    ON olist_order_payments_dataset (order_id);
CREATE INDEX IF NOT EXISTS idx_order_reviews_order
    ON olist_order_reviews_dataset (order_id);
CREATE INDEX IF NOT EXISTS idx_geolocation_zip_prefix
    ON olist_geolocation_dataset (geolocation_zip_code_prefix);
