from tools import (
    search_product,
    calculator,
    knowledge_lookup
)


def main():

    print("\n===== SEARCH TOOL =====")

    product = search_product.invoke({
        "product_name": "Laptop"
    })

    print(product)

    print("\n===== KNOWLEDGE LOOKUP =====")

    gst = knowledge_lookup.invoke({
        "key": "gst_rates.laptop"
    })

    print(gst)

    print("\n===== CALCULATOR TOOL =====")

    gst_amount = calculator.invoke({
        "operation": "percentage",
        "value1": product["price"],
        "value2": gst["value"]
    })

    print(gst_amount)

    final_amount = calculator.invoke({
        "operation": "add",
        "value1": product["price"],
        "value2": gst_amount["result"]
    })

    print(final_amount)


if __name__ == "__main__":
    main()